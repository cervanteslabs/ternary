"""Tests for exact block_tq2_0 bit-packing roundtrip, wrapping, and optimal PTQ."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from transformers import Glm4MoeConfig, Glm4MoeForCausalLM, GPTNeoXConfig, GPTNeoXForCausalLM
from transformers.models.glm4_moe.modeling_glm4_moe import Glm4MoeTopkRouter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.quant_group256 import (  # noqa: E402
    Group256Linear,
    QK_K,
    set_crystallization_lambda,
    snap_group256_weights,
    snap_tensor_group256,
    unwrap_and_snap_for_export,
    wrap_model_group256,
)


def _c_lroundf(val: float) -> int:
    """Exact mirror of C99 lroundf (round half away from zero)."""
    return int(math.copysign(math.floor(abs(val) + 0.5), val))


def quantize_row_tq2_0_ref_py(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pure Python/NumPy exact mirror of ggml quantize_row_tq2_0_ref (ggml-quants.c:2398).

    Returns ``(qs_bytes, d_fp16)`` with ``nb = k // 256`` blocks where:
      - ``qs_bytes`` has shape ``(nb, 64)``, dtype ``uint8``
      - ``d_fp16`` has shape ``(nb,)``, dtype ``float16``
    Total size per block is ``64 + 2 = 66`` bytes (``2.0625`` bpw).
    """
    x_f32 = np.asarray(x, dtype=np.float32).reshape(-1)
    assert x_f32.size % QK_K == 0
    nb = x_f32.size // QK_K
    qs = np.zeros((nb, QK_K // 4), dtype=np.uint8)
    d_arr = np.zeros((nb,), dtype=np.float16)

    for i in range(nb):
        blk = x_f32[i * QK_K : (i + 1) * QK_K]
        amax = float(np.max(np.abs(blk)))
        d = np.float32(amax)
        inv_d = np.float32(1.0) / d if d != 0.0 else np.float32(0.0)
        d_arr[i] = np.float16(d)

        off = 0
        for j in (0, 32):
            for m in range(32):
                q = 0
                for n in range(4):
                    v = float(blk[off + m + n * 32]) * float(inv_d)
                    xi = _c_lroundf(v) + 1
                    q += (xi & 3) << (2 * n)
                qs[i, j + m] = q & 0xFF
            off += 4 * 32
    return qs, d_arr


def dequantize_row_tq2_0_py(qs: np.ndarray, d_arr: np.ndarray) -> np.ndarray:
    """Pure Python/NumPy exact mirror of ggml dequantize_row_tq2_0 (ggml-quants.c:2485)."""
    nb = d_arr.shape[0]
    out = np.zeros((nb * QK_K,), dtype=np.float32)
    pos = 0
    for i in range(nb):
        d = np.float32(d_arr[i])
        for j in (0, 32):
            for l_idx in range(4):
                for m in range(32):
                    q = (int(qs[i, j + m]) >> (l_idx * 2)) & 3
                    out[pos] = np.float32(q - 1) * d
                    pos += 1
    return out


def assert_tq2_0_exact_zero_error(tensor: torch.Tensor) -> None:
    arr_fp16 = tensor.detach().cpu().to(torch.float16).numpy()
    qs, d_arr = quantize_row_tq2_0_ref_py(arr_fp16.astype(np.float32))
    assert qs.shape[1] == 64
    assert qs.dtype == np.uint8
    assert d_arr.dtype == np.float16
    # Verify exact block byte layout: 66 bytes per 256 elements = 2.0625 bpw
    bytes_per_block = qs.shape[1] + d_arr.itemsize
    assert bytes_per_block == 66
    assert (bytes_per_block * 8) / QK_K == pytest.approx(2.0625)

    recon = dequantize_row_tq2_0_py(qs, d_arr).reshape(arr_fp16.shape).astype(np.float16)
    max_abs_diff = float(np.max(np.abs(recon.astype(np.float32) - arr_fp16.astype(np.float32))))
    assert max_abs_diff == 0.0, f"Expected exact 0.0 roundtrip error, got {max_abs_diff}"


@pytest.mark.parametrize("scale_mode", ["absmean", "l2_opt"])
def test_tq2_0_roundtrip_gaussian_exact_zero(scale_mode: str) -> None:
    torch.manual_seed(123)
    w = torch.randn(16, 512, dtype=torch.float32) * 0.05
    w_snap, stats = snap_tensor_group256(w, scale_mode=scale_mode, out_dtype=torch.float16)
    assert w_snap.dtype == torch.float16
    assert stats["fp16_overflow_blocks"] == 0
    assert_tq2_0_exact_zero_error(w_snap)


@pytest.mark.parametrize("scale_mode", ["absmean", "l2_opt"])
def test_tq2_0_roundtrip_edge_cases(scale_mode: str) -> None:
    w = torch.zeros(4, 256, dtype=torch.float32)
    # Row 0: all zero
    # Row 1: tiny subnormal below FP16 min
    w[1] = 1e-10
    # Row 2: giant outlier exceeding FP16_MAX (65504)
    w[2] = 1e6
    # Row 3: single spike so almost all weights round to 0
    w[3, 17] = 5.0

    w_snap, _ = snap_tensor_group256(w, scale_mode=scale_mode, out_dtype=torch.float16)
    assert torch.isfinite(w_snap).all()
    assert_tq2_0_exact_zero_error(w_snap)


def test_bfloat16_snap_rejected() -> None:
    w = torch.randn(4, 256, dtype=torch.float32)
    with pytest.raises(ValueError, match="bfloat16"):
        snap_tensor_group256(w, out_dtype=torch.bfloat16)


def test_l2_opt_ptq_beats_naive_amax_ternary() -> None:
    torch.manual_seed(7)
    w = torch.randn(64, 512, dtype=torch.float32)

    # Naive amax ternary baseline: alpha = max |w|, q = round(w / alpha)
    wg = w.reshape(64, 2, 256)
    amax = wg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
    q_naive = torch.clamp(torch.round(wg / amax), -1.0, 1.0)
    w_naive = (q_naive * amax).reshape_as(w)
    err_naive = float((w - w_naive).square().mean().item())

    w_opt, _ = snap_tensor_group256(w, scale_mode="l2_opt", l2_iters=5, l2_grid=19, out_dtype=torch.float16)
    err_opt = float((w - w_opt.float()).square().mean().item())

    assert err_opt < err_naive * 0.5, f"Expected l2_opt ({err_opt}) << naive amax ({err_naive})"
    assert_tq2_0_exact_zero_error(w_opt)


def test_gptneox_wrap_train_unwrap_and_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = GPTNeoXConfig(
        vocab_size=512,
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=512,
    )
    model = GPTNeoXForCausalLM(cfg)
    summary = wrap_model_group256(model, scale_mode="absmean", lam=0.0)
    # 2 layers * (qkv, dense, h_to_4h, 4h_to_h) = 8 wrapped linears
    assert summary["wrapped_layers"] == 8
    assert summary["non_256_linear_layers"] == []
    assert isinstance(model.embed_out, nn.Linear)
    assert not isinstance(model.embed_out, Group256Linear)

    # Exercise lam = 0.0, 0.5, 1.0 with forward + backward
    x = torch.randint(0, 512, (2, 16))
    for lam in (0.0, 0.5, 1.0):
        n_upd = set_crystallization_lambda(model, lam)
        assert n_upd == 8
        model.zero_grad(set_to_none=True)
        out = model(input_ids=x, labels=x, use_cache=False)
        out.loss.backward()
        assert torch.isfinite(out.loss)
        grad = model.gpt_neox.layers[0].attention.query_key_value.weight.grad
        assert grad is not None and torch.isfinite(grad).all() and grad.abs().sum() > 0

    model, snap_stats = unwrap_and_snap_for_export(model, out_dtype=torch.float16, snap_weights=True)
    assert snap_stats["snapped_layers"] == 8
    assert all(not isinstance(m, Group256Linear) for m in model.modules())

    # Verify zero TQ2_0 roundtrip error on every wrapped linear layer
    for layer in model.gpt_neox.layers:
        for lin in (
            layer.attention.query_key_value,
            layer.attention.dense,
            layer.mlp.dense_h_to_4h,
            layer.mlp.dense_4h_to_h,
        ):
            assert isinstance(lin, nn.Linear)
            assert lin.weight.dtype == torch.float16
            assert_tq2_0_exact_zero_error(lin.weight)

    # Verify native HF save/reload
    save_dir = tmp_path / "neox_native"
    model.save_pretrained(save_dir, safe_serialization=True)
    reloaded = GPTNeoXForCausalLM.from_pretrained(save_dir)
    assert all(not isinstance(m, Group256Linear) for m in reloaded.modules())


def test_glm4moe_wrap_router_excluded_and_experts_snapped(tmp_path: Path) -> None:
    torch.manual_seed(1)
    cfg = Glm4MoeConfig(
        vocab_size=512,
        hidden_size=256,
        intermediate_size=512,
        moe_intermediate_size=256,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        first_k_dense_replace=1,
        n_routed_experts=4,
        n_shared_experts=1,
        num_experts_per_tok=2,
        n_group=1,
        topk_group=1,
        head_dim=64,
    )
    model = Glm4MoeForCausalLM(cfg)
    summary = wrap_model_group256(model, scale_mode="l2_opt", l2_iters=3, lam=0.5)
    # Layer 0: 4 attn + 3 dense mlp = 7
    # Layer 1: 4 attn + 4*3 routed experts + 3 shared experts = 19
    assert summary["wrapped_layers"] == 26
    assert summary["non_256_linear_layers"] == []
    assert isinstance(model.lm_head, nn.Linear)
    assert not isinstance(model.lm_head, Group256Linear)
    assert isinstance(model.model.layers[1].mlp.gate, Glm4MoeTopkRouter)
    assert model.model.layers[1].mlp.gate.e_score_correction_bias.dtype == torch.float32

    x = torch.randint(0, 512, (2, 16))
    out = model(input_ids=x, labels=x, use_cache=False)
    out.loss.backward()
    assert torch.isfinite(out.loss)
    assert model.model.layers[1].mlp.gate.weight.grad is not None

    model, snap_stats = unwrap_and_snap_for_export(model, out_dtype=torch.float16, snap_weights=True)
    assert snap_stats["snapped_layers"] == 26
    assert all(not isinstance(m, Group256Linear) for m in model.modules())
    for exp in model.model.layers[1].mlp.experts:
        assert_tq2_0_exact_zero_error(exp.gate_proj.weight)
        assert_tq2_0_exact_zero_error(exp.up_proj.weight)
        assert_tq2_0_exact_zero_error(exp.down_proj.weight)
    assert_tq2_0_exact_zero_error(model.model.layers[1].mlp.shared_experts.down_proj.weight)

    save_dir = tmp_path / "glm4moe_native"
    model.save_pretrained(save_dir, safe_serialization=True)
    reloaded = Glm4MoeForCausalLM.from_pretrained(save_dir)
    assert isinstance(reloaded.model.layers[1].mlp.gate, Glm4MoeTopkRouter)


def test_non_256_architecture_flagged() -> None:
    cfg = GPTNeoXConfig(
        vocab_size=512,
        hidden_size=384,
        num_hidden_layers=1,
        num_attention_heads=6,
        intermediate_size=768,
    )
    model = GPTNeoXForCausalLM(cfg)
    summary = wrap_model_group256(model)
    # dense_4h_to_h has in_features=768 (768 % 256 == 0); the other 3 layer linears have in_features=384
    assert summary["wrapped_layers"] == 1
    flagged_names = {entry["name"] for entry in summary["non_256_linear_layers"]}
    assert flagged_names == {
        "gpt_neox.layers.0.attention.query_key_value",
        "gpt_neox.layers.0.attention.dense",
        "gpt_neox.layers.0.mlp.dense_h_to_4h",
    }
    # lm_head / embed_out should NOT show up as a non_256_linear_layer warning
    assert "embed_out" not in flagged_names

    snap_summary = snap_group256_weights(model)
    assert snap_summary["snapped_layers"] == 0
    assert len(snap_summary["non_256_linear_layers"]) == 3
