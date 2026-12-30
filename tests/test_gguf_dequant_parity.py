"""Unit and optional real-GGUF parity tests for eval/eval_gguf_bpb.py."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import gguf
import gguf.quants as gq
import numpy as np
import pytest
import torch
from transformers import AutoModelForCausalLM, Glm4MoeConfig, Glm4MoeForCausalLM, GPTNeoXConfig, GPTNeoXForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.eval_gguf_bpb import (  # noqa: E402
    _unpermute_gptneox_qkv_bias,
    _unpermute_gptneox_qkv_weight,
    dequantize_tq2_0_fallback,
    load_model_from_gguf,
)
from src.quant_group256 import snap_tensor_group256  # noqa: E402


def _permute_gptneox_qkv_weight_to_gguf(w: torch.Tensor, n_head: int, hidden_size: int) -> torch.Tensor:
    head_dim = hidden_size // n_head
    qkv = w.reshape(n_head, 3, head_dim, hidden_size)
    return torch.cat(
        (
            qkv[:, 0, :, :].reshape(-1, hidden_size),
            qkv[:, 1, :, :].reshape(-1, hidden_size),
            qkv[:, 2, :, :].reshape(-1, hidden_size),
        ),
        dim=0,
    )


def _permute_gptneox_qkv_bias_to_gguf(b: torch.Tensor, n_head: int, hidden_size: int) -> torch.Tensor:
    head_dim = hidden_size // n_head
    qkv = b.reshape(n_head, 3, head_dim)
    return torch.cat(
        (
            qkv[:, 0, :].reshape(hidden_size),
            qkv[:, 1, :].reshape(hidden_size),
            qkv[:, 2, :].reshape(hidden_size),
        ),
        dim=0,
    )


def test_gptneox_qkv_inverse_permutation_exact() -> None:
    torch.manual_seed(42)
    n_head = 12
    hidden_size = 768
    w = torch.randn(3 * hidden_size, hidden_size)
    b = torch.randn(3 * hidden_size)

    w_gguf = _permute_gptneox_qkv_weight_to_gguf(w, n_head, hidden_size)
    b_gguf = _permute_gptneox_qkv_bias_to_gguf(b, n_head, hidden_size)

    w_back = _unpermute_gptneox_qkv_weight(w_gguf, n_head, hidden_size)
    b_back = _unpermute_gptneox_qkv_bias(b_gguf, n_head, hidden_size)

    assert torch.equal(w, w_back)
    assert torch.equal(b, b_back)


def test_tq2_0_fallback_matches_gguf_quants_exact() -> None:
    torch.manual_seed(13)
    w = torch.randn(8, 512, dtype=torch.float32) * 0.1
    w_snap, _ = snap_tensor_group256(w, scale_mode="l2_opt", out_dtype=torch.float16)
    arr = w_snap.numpy().astype(np.float32)
    packed = gq.quantize(arr, gguf.GGMLQuantizationType.TQ2_0)
    dq_lib = gq.dequantize(packed, gguf.GGMLQuantizationType.TQ2_0)
    dq_fb = dequantize_tq2_0_fallback(packed, arr.shape)
    assert dq_fb.shape == arr.shape
    assert float(np.max(np.abs(dq_lib - dq_fb))) == 0.0
    assert float(np.max(np.abs(dq_fb - arr))) == 0.0


def test_synthetic_gptneox_untied_output_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(1)
    cfg = GPTNeoXConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        tie_word_embeddings=True,
    )
    hf_dir = tmp_path / "hf_neox"
    model = GPTNeoXForCausalLM(cfg)
    model.save_pretrained(hf_dir)

    gguf_path = tmp_path / "neox.gguf"
    writer = gguf.GGUFWriter(str(gguf_path), "gptneox")
    n_head, hidden = cfg.num_attention_heads, cfg.hidden_size
    sd = model.state_dict()
    writer.add_tensor("token_embd.weight", sd["gpt_neox.embed_in.weight"].numpy().astype(np.float32))
    # Deliberately distinct output.weight to confirm untying preserves both tensors.
    out_w = (sd["gpt_neox.embed_in.weight"] + 0.5).numpy().astype(np.float32)
    writer.add_tensor("output.weight", out_w)
    writer.add_tensor("output_norm.weight", sd["gpt_neox.final_layer_norm.weight"].numpy().astype(np.float32))
    writer.add_tensor("output_norm.bias", sd["gpt_neox.final_layer_norm.bias"].numpy().astype(np.float32))
    for i in range(cfg.num_hidden_layers):
        p = f"gpt_neox.layers.{i}"
        writer.add_tensor(f"blk.{i}.attn_norm.weight", sd[f"{p}.input_layernorm.weight"].numpy().astype(np.float32))
        writer.add_tensor(f"blk.{i}.attn_norm.bias", sd[f"{p}.input_layernorm.bias"].numpy().astype(np.float32))
        writer.add_tensor(f"blk.{i}.ffn_norm.weight", sd[f"{p}.post_attention_layernorm.weight"].numpy().astype(np.float32))
        writer.add_tensor(f"blk.{i}.ffn_norm.bias", sd[f"{p}.post_attention_layernorm.bias"].numpy().astype(np.float32))
        writer.add_tensor(
            f"blk.{i}.attn_qkv.weight",
            _permute_gptneox_qkv_weight_to_gguf(sd[f"{p}.attention.query_key_value.weight"], n_head, hidden)
            .numpy()
            .astype(np.float32),
        )
        writer.add_tensor(
            f"blk.{i}.attn_qkv.bias",
            _permute_gptneox_qkv_bias_to_gguf(sd[f"{p}.attention.query_key_value.bias"], n_head, hidden)
            .numpy()
            .astype(np.float32),
        )
        writer.add_tensor(f"blk.{i}.attn_output.weight", sd[f"{p}.attention.dense.weight"].numpy().astype(np.float32))
        writer.add_tensor(f"blk.{i}.attn_output.bias", sd[f"{p}.attention.dense.bias"].numpy().astype(np.float32))
        writer.add_tensor(f"blk.{i}.ffn_up.weight", sd[f"{p}.mlp.dense_h_to_4h.weight"].numpy().astype(np.float32))
        writer.add_tensor(f"blk.{i}.ffn_up.bias", sd[f"{p}.mlp.dense_h_to_4h.bias"].numpy().astype(np.float32))
        writer.add_tensor(f"blk.{i}.ffn_down.weight", sd[f"{p}.mlp.dense_4h_to_h.weight"].numpy().astype(np.float32))
        writer.add_tensor(f"blk.{i}.ffn_down.bias", sd[f"{p}.mlp.dense_4h_to_h.bias"].numpy().astype(np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    reloaded, info = load_model_from_gguf(gguf_path, hf_dir, device="cpu", dtype=torch.float32)
    assert info["tied_embeddings_effective"] is False
    assert torch.equal(reloaded.gpt_neox.embed_in.weight, sd["gpt_neox.embed_in.weight"])
    assert torch.equal(reloaded.embed_out.weight, torch.from_numpy(out_w))

    # When output.weight equals embed_in.weight, logits match exactly.
    x = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        reloaded.embed_out.weight.copy_(reloaded.gpt_neox.embed_in.weight)
        diff = (model(x).logits - reloaded(x).logits).abs().max().item()
    assert diff == 0.0


def test_synthetic_glm4moe_tied_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(2)
    cfg = Glm4MoeConfig(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=256,
        moe_intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        first_k_dense_replace=0,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        head_dim=64,
        use_qk_norm=True,
        tie_word_embeddings=True,
    )
    hf_dir = tmp_path / "hf_glm"
    model = Glm4MoeForCausalLM(cfg).eval()
    model.save_pretrained(hf_dir)
    sd = model.state_dict()

    gguf_path = tmp_path / "glm.gguf"
    writer = gguf.GGUFWriter(str(gguf_path), "glm4moe")
    writer.add_tensor("token_embd.weight", sd["model.embed_tokens.weight"].numpy().astype(np.float32))
    writer.add_tensor("output_norm.weight", sd["model.norm.weight"].numpy().astype(np.float32))
    for i in range(cfg.num_hidden_layers):
        p = f"model.layers.{i}"
        writer.add_tensor(f"blk.{i}.attn_norm.weight", sd[f"{p}.input_layernorm.weight"].numpy().astype(np.float32))
        writer.add_tensor(
            f"blk.{i}.post_attention_norm.weight", sd[f"{p}.post_attention_layernorm.weight"].numpy().astype(np.float32)
        )
        for g_name, h_name in (("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj"), ("output", "o_proj")):
            writer.add_tensor(f"blk.{i}.attn_{g_name}.weight", sd[f"{p}.self_attn.{h_name}.weight"].numpy().astype(np.float32))
        writer.add_tensor(f"blk.{i}.attn_q_norm.weight", sd[f"{p}.self_attn.q_norm.weight"].numpy().astype(np.float32))
        writer.add_tensor(f"blk.{i}.attn_k_norm.weight", sd[f"{p}.self_attn.k_norm.weight"].numpy().astype(np.float32))
        writer.add_tensor(f"blk.{i}.ffn_gate_inp.weight", sd[f"{p}.mlp.gate.weight"].numpy().astype(np.float32))
        writer.add_tensor(
            f"blk.{i}.exp_probs_b.bias", sd[f"{p}.mlp.gate.e_score_correction_bias"].numpy().astype(np.float32)
        )
        for proj in ("gate", "up", "down"):
            writer.add_tensor(
                f"blk.{i}.ffn_{proj}_shexp.weight",
                sd[f"{p}.mlp.shared_experts.{proj}_proj.weight"].numpy().astype(np.float32),
            )
            stacked = torch.stack(
                [sd[f"{p}.mlp.experts.{e}.{proj}_proj.weight"] for e in range(cfg.n_routed_experts)],
                dim=0,
            )
            writer.add_tensor(f"blk.{i}.ffn_{proj}_exps.weight", stacked.numpy().astype(np.float32))
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    reloaded, info = load_model_from_gguf(gguf_path, hf_dir, device="cpu", dtype=torch.float32)
    assert info["tied_embeddings_effective"] is True
    assert reloaded.lm_head.weight.data_ptr() == reloaded.model.embed_tokens.weight.data_ptr()

    x = torch.randint(0, 256, (2, 16))
    with torch.no_grad():
        diff = (model(x).logits - reloaded(x).logits).abs().max().item()
    assert diff == 0.0


def _env_pair(gguf_var: str, hf_var: str) -> tuple[Path, Path] | None:
    g = os.environ.get(gguf_var)
    h = os.environ.get(hf_var)
    if not g or not h:
        return None
    gp, hp = Path(g), Path(h)
    if not gp.exists() or not hp.exists():
        return None
    return gp, hp


def test_real_baseline_f16_logit_parity() -> None:
    pair = _env_pair("PARITY_BASELINE_GGUF", "PARITY_BASELINE_HF")
    if pair is None:
        pytest.skip("Set PARITY_BASELINE_GGUF and PARITY_BASELINE_HF to run real parity check")
    gp, hp = pair
    ref = AutoModelForCausalLM.from_pretrained(str(hp), dtype=torch.float32).eval()
    rec, _ = load_model_from_gguf(gp, hp, device="cpu", dtype=torch.float32)
    torch.manual_seed(0)
    x = torch.randint(0, ref.config.vocab_size, (2, 64))
    with torch.no_grad():
        logits_ref = ref(x).logits
        logits_rec = rec(x).logits
        diff_vs_fp32 = (logits_ref - logits_rec).abs()
        # Verify exact 0.0 match against HF weights rounded to match GGUF F16/F32 storage.
        for k, v in ref.state_dict().items():
            if v.ndim >= 2:
                v.copy_(v.half().float())
        diff_vs_f16_ref = (ref(x).logits - logits_rec).abs().max().item()
    assert diff_vs_f16_ref == 0.0, f"Baseline F16 GGUF vs FP16-rounded HF diff={diff_vs_f16_ref}"
    assert diff_vs_fp32.max().item() < 1e-2, f"Baseline F16 GGUF max_abs_logit_diff={diff_vs_fp32.max().item()}"


def test_real_glm4moe_f16_logit_parity() -> None:
    pair = _env_pair("PARITY_GLM4_GGUF", "PARITY_GLM4_HF")
    if pair is None:
        pytest.skip("Set PARITY_GLM4_GGUF and PARITY_GLM4_HF to run real parity check")
    gp, hp = pair
    ref = AutoModelForCausalLM.from_pretrained(str(hp), dtype=torch.float32).eval()
    rec, _ = load_model_from_gguf(gp, hp, device="cpu", dtype=torch.float32)
    torch.manual_seed(0)
    x = torch.randint(0, ref.config.vocab_size, (2, 64))
    with torch.no_grad():
        logits_ref = ref(x).logits
        logits_rec = rec(x).logits
        diff_vs_fp32 = (logits_ref - logits_rec).abs()
        # Match GGUF storage dtypes: 2D+ tensors are F16 except router gates (mlp.gate.weight) kept in F32.
        ref_sd = ref.state_dict()
        rec_sd = rec.state_dict()
        max_w_diff = 0.0
        for k, v in ref_sd.items():
            if v.ndim >= 2 and not k.endswith(".mlp.gate.weight"):
                v.copy_(v.half().float())
            d = (v.float() - rec_sd[k].float()).abs().max().item()
            if d > max_w_diff:
                max_w_diff = d
        diff_vs_f16_ref = (ref(x).logits - logits_rec).abs().max().item()
    assert max_w_diff == 0.0, f"Glm4Moe F16 GGUF vs F16/F32-matched HF max_weight_diff={max_w_diff}"
    # Allow ~1e-5 for CPU MoE scatter/add reduction order differences with identical weights.
    assert diff_vs_f16_ref < 1e-4, f"Glm4Moe F16 GGUF vs F16/F32-matched HF logit diff={diff_vs_f16_ref}"
    assert diff_vs_fp32.mean().item() < 2e-3, f"Glm4Moe F16 GGUF mean_abs_logit_diff={diff_vs_fp32.mean().item()}"
    assert diff_vs_fp32.max().item() < 2e-2, f"Glm4Moe F16 GGUF max_abs_logit_diff={diff_vs_fp32.max().item()}"


def test_real_glm4moe_tq2_weight_parity() -> None:
    pair = _env_pair("PARITY_GLM4_TQ2_GGUF", "PARITY_GLM4_TQ2_HF")
    if pair is None:
        pytest.skip("Set PARITY_GLM4_TQ2_GGUF and PARITY_GLM4_TQ2_HF to run real parity check")
    gp, hp = pair
    ref = AutoModelForCausalLM.from_pretrained(str(hp), dtype=torch.float32).eval()
    rec, info = load_model_from_gguf(gp, hp, device="cpu", dtype=torch.float32)
    assert info["tensor_type_counts"].get("TQ2_0", 0) == 120

    ref_sd = ref.state_dict()
    rec_sd = rec.state_dict()
    checked = 0
    max_diff = 0.0
    for name, ref_w in ref_sd.items():
        if name.endswith(
            (
                ".self_attn.q_proj.weight",
                ".self_attn.k_proj.weight",
                ".self_attn.v_proj.weight",
                ".self_attn.o_proj.weight",
                ".shared_experts.gate_proj.weight",
                ".shared_experts.up_proj.weight",
                ".shared_experts.down_proj.weight",
                ".gate_proj.weight",
                ".up_proj.weight",
                ".down_proj.weight",
            )
        ):
            d = (ref_w.float() - rec_sd[name].float()).abs().max().item()
            if d > max_diff:
                max_diff = d
            checked += 1
    assert checked == 1236, f"Expected 1236 TQ2_0 weight tensors, checked {checked}"
    assert max_diff == 0.0, f"Expected exact 0.0 weight diff on all 1236 TQ2_0 tensors, got {max_diff}"
