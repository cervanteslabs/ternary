"""Dequantize a llama.cpp GGUF back to PyTorch and evaluate official BPB v1.2 + FLORES-200.

Supports GPTNeoXForCausalLM and Glm4MoeForCausalLM models exported via llama.cpp
(F16, F32, BF16, Q4_K_M, Q2_K, IQ2_XXS, TQ2_0, etc.), reconstructing exact per-tensor
weights via ``gguf.quants.dequantize`` (with an exact ``dequantize_row_tq2_0`` fallback
matching ggml-quants.c) and evaluating directly through parametro-golfo's
``diagnostico_transferencia.py`` functions.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gguf
import gguf.quants as gq
import numpy as np
import torch
from transformers import AutoConfig, AutoModelForCausalLM

QK_K = 256
TQ2_0_BLOCK_BYTES = QK_K // 4 + 2  # 64 packed 2-bit bytes + 2-byte FP16 scale

_RE_BLK = re.compile(r"^blk\.(\d+)\.(.+)$")
_RE_EXPS = re.compile(r"^ffn_(gate|up|down)_exps\.weight$")
_RE_SHEXP = re.compile(r"^ffn_(gate|up|down)_shexp\.weight$")
_RE_DENSE_MLP = re.compile(r"^ffn_(gate|up|down)\.(weight|bias)$")
_RE_GLM_ATTN = re.compile(r"^attn_(q|k|v|output)\.(weight|bias)$")
_RE_GLM_QKNORM = re.compile(r"^attn_(q|k)_norm\.weight$")


def dequantize_tq2_0_fallback(raw: np.ndarray, logical_shape: Tuple[int, ...]) -> np.ndarray:
    """Exact NumPy mirror of ggml ``dequantize_row_tq2_0`` (ggml-quants.c:2485)."""
    n_elems = 1
    for d in logical_shape:
        n_elems *= int(d)
    if n_elems % QK_K != 0:
        raise ValueError(f"TQ2_0 element count {n_elems} is not divisible by {QK_K}")
    nb = n_elems // QK_K
    flat = np.asarray(raw, dtype=np.uint8).reshape(nb, TQ2_0_BLOCK_BYTES)
    qs = flat[:, : QK_K // 4]
    d = flat[:, QK_K // 4 :].copy().view(np.float16).astype(np.float32)  # (nb, 1)

    # Unpack 64 bytes -> 256 values in {-1, 0, 1} matching the ggml nested loop:
    # for j in (0, 32): for l in range(4): for m in range(32): q = (qs[j+m] >> (2*l)) & 3
    qs = qs.reshape(nb, 2, 1, 32)
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)
    unpacked = ((qs >> shifts) & 0x03).astype(np.int8) - np.int8(1)
    out = unpacked.reshape(nb, QK_K).astype(np.float32) * d
    return out.reshape(logical_shape)


def _logical_gguf_shape(tensor: Any, target_ndim: Optional[int] = None) -> Tuple[int, ...]:
    """Convert GGUF tensor shape (ne0, ne1, ..., innermost first) to PyTorch row-major shape."""
    dims = [int(d) for d in tensor.shape]
    while len(dims) > 1 and dims[-1] == 1:
        dims.pop()
    shape = tuple(reversed(dims))
    if target_ndim is not None and len(shape) != target_ndim:
        # Handle edge case where leading/trailing dim is genuinely 1 (e.g., n_experts == 1)
        rev_all = tuple(int(d) for d in reversed(tensor.shape))
        shape = rev_all[-target_ndim:]
    return shape


def dequantize_gguf_tensor(tensor: Any) -> np.ndarray:
    """Dequantize a single GGUFReader tensor to contiguous float32 numpy array."""
    qtype = tensor.tensor_type
    data = tensor.data
    try:
        arr = gq.dequantize(data, qtype)
    except (KeyError, NotImplementedError, ValueError):
        if qtype == gguf.GGMLQuantizationType.TQ2_0:
            return dequantize_tq2_0_fallback(data, _logical_gguf_shape(tensor))
        raise
    arr = np.asarray(arr, dtype=np.float32)
    logical = _logical_gguf_shape(tensor)
    if arr.shape != logical:
        expected = int(np.prod(logical))
        if arr.size != expected:
            raise ValueError(
                f"Dequantized size mismatch for {tensor.name}: got {arr.shape} ({arr.size}), "
                f"expected logical {logical} ({expected}) from t.shape={list(tensor.shape)}"
            )
        arr = arr.reshape(logical)
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    if not arr.flags.writeable:
        arr = arr.copy()
    return arr


def _read_gguf_arch(reader: gguf.GGUFReader) -> str:
    field = reader.fields.get("general.architecture")
    if field is None:
        raise ValueError("GGUF metadata missing general.architecture")
    return str(field.contents())


def _unpermute_gptneox_qkv_weight(w: torch.Tensor, n_head: int, hidden_size: int) -> torch.Tensor:
    """Inverse of conversion/gptneox.py: [Q_all | K_all | V_all] -> HF interleaved per head."""
    head_dim = hidden_size // n_head
    return (
        w.reshape(3, n_head, head_dim, hidden_size)
        .permute(1, 0, 2, 3)
        .contiguous()
        .reshape(3 * hidden_size, hidden_size)
    )


def _unpermute_gptneox_qkv_bias(b: torch.Tensor, n_head: int, hidden_size: int) -> torch.Tensor:
    """Inverse of conversion/gptneox.py bias reorder: [Q_all | K_all | V_all] -> HF interleaved."""
    head_dim = hidden_size // n_head
    return (
        b.reshape(3, n_head, head_dim)
        .permute(1, 0, 2)
        .contiguous()
        .reshape(3 * hidden_size)
    )


def _map_gptneox_tensors(
    reader: gguf.GGUFReader,
    config: Any,
) -> Dict[str, torch.Tensor]:
    n_head = int(config.num_attention_heads)
    hidden_size = int(config.hidden_size)
    sd: Dict[str, torch.Tensor] = {}

    for t in reader.tensors:
        name = t.name
        w = torch.from_numpy(dequantize_gguf_tensor(t))

        if name == "token_embd.weight":
            sd["gpt_neox.embed_in.weight"] = w
        elif name == "output.weight":
            sd["embed_out.weight"] = w
        elif name == "output_norm.weight":
            sd["gpt_neox.final_layer_norm.weight"] = w
        elif name == "output_norm.bias":
            sd["gpt_neox.final_layer_norm.bias"] = w
        else:
            m = _RE_BLK.match(name)
            if not m:
                raise ValueError(f"Unmapped GPTNeoX GGUF tensor: {name}")
            idx, rest = m.group(1), m.group(2)
            prefix = f"gpt_neox.layers.{idx}"
            if rest == "attn_qkv.weight":
                sd[f"{prefix}.attention.query_key_value.weight"] = _unpermute_gptneox_qkv_weight(
                    w, n_head, hidden_size
                )
            elif rest == "attn_qkv.bias":
                sd[f"{prefix}.attention.query_key_value.bias"] = _unpermute_gptneox_qkv_bias(
                    w, n_head, hidden_size
                )
            elif rest in ("attn_output.weight", "attn_output.bias"):
                suffix = rest.split(".", 1)[1]
                sd[f"{prefix}.attention.dense.{suffix}"] = w
            elif rest in ("ffn_up.weight", "ffn_up.bias"):
                suffix = rest.split(".", 1)[1]
                sd[f"{prefix}.mlp.dense_h_to_4h.{suffix}"] = w
            elif rest in ("ffn_down.weight", "ffn_down.bias"):
                suffix = rest.split(".", 1)[1]
                sd[f"{prefix}.mlp.dense_4h_to_h.{suffix}"] = w
            elif rest in ("attn_norm.weight", "attn_norm.bias"):
                suffix = rest.split(".", 1)[1]
                sd[f"{prefix}.input_layernorm.{suffix}"] = w
            elif rest in ("ffn_norm.weight", "ffn_norm.bias"):
                suffix = rest.split(".", 1)[1]
                sd[f"{prefix}.post_attention_layernorm.{suffix}"] = w
            else:
                raise ValueError(f"Unmapped GPTNeoX GGUF tensor: {name}")
    return sd


def _map_glm4_moe_tensors(
    reader: gguf.GGUFReader,
    config: Any,
) -> Dict[str, torch.Tensor]:
    n_experts = int(config.n_routed_experts)
    sd: Dict[str, torch.Tensor] = {}

    for t in reader.tensors:
        name = t.name
        w = torch.from_numpy(dequantize_gguf_tensor(t))

        if name == "token_embd.weight":
            sd["model.embed_tokens.weight"] = w
        elif name == "output.weight":
            sd["lm_head.weight"] = w
        elif name == "output_norm.weight":
            sd["model.norm.weight"] = w
        else:
            m = _RE_BLK.match(name)
            if not m:
                raise ValueError(f"Unmapped Glm4Moe GGUF tensor: {name}")
            idx, rest = m.group(1), m.group(2)
            prefix = f"model.layers.{idx}"

            if rest == "attn_norm.weight":
                sd[f"{prefix}.input_layernorm.weight"] = w
            elif rest == "post_attention_norm.weight":
                sd[f"{prefix}.post_attention_layernorm.weight"] = w
            elif rest == "ffn_gate_inp.weight":
                sd[f"{prefix}.mlp.gate.weight"] = w
            elif rest == "exp_probs_b.bias":
                sd[f"{prefix}.mlp.gate.e_score_correction_bias"] = w
            elif (ma := _RE_GLM_ATTN.match(rest)):
                proj_gguf, suffix = ma.group(1), ma.group(2)
                proj_hf = "o_proj" if proj_gguf == "output" else f"{proj_gguf}_proj"
                sd[f"{prefix}.self_attn.{proj_hf}.{suffix}"] = w
            elif (mq := _RE_GLM_QKNORM.match(rest)):
                sd[f"{prefix}.self_attn.{mq.group(1)}_norm.weight"] = w
            elif (ms := _RE_SHEXP.match(rest)):
                sd[f"{prefix}.mlp.shared_experts.{ms.group(1)}_proj.weight"] = w
            elif (me := _RE_EXPS.match(rest)):
                proj_name = me.group(1)
                if w.ndim == 2 and n_experts == 1:
                    w = w.unsqueeze(0)
                if w.ndim != 3 or w.shape[0] != n_experts:
                    raise ValueError(
                        f"Unexpected expert tensor shape for {name}: {tuple(w.shape)}, "
                        f"expected first dim n_experts={n_experts}"
                    )
                for eid in range(n_experts):
                    sd[f"{prefix}.mlp.experts.{eid}.{proj_name}_proj.weight"] = w[eid].contiguous()
            elif (md := _RE_DENSE_MLP.match(rest)):
                sd[f"{prefix}.mlp.{md.group(1)}_proj.{md.group(2)}"] = w
            else:
                raise ValueError(f"Unmapped Glm4Moe GGUF tensor: {name}")
    return sd


def load_model_from_gguf(
    gguf_path: str | Path,
    hf_config_dir: str | Path,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tuple[Any, Dict[str, Any]]:
    """Dequantize a GGUF file into a PyTorch GPTNeoXForCausalLM or Glm4MoeForCausalLM model."""
    gguf_path = Path(gguf_path)
    hf_config_dir = Path(hf_config_dir)

    reader = gguf.GGUFReader(str(gguf_path), "r")
    gguf_arch = _read_gguf_arch(reader)
    type_counts = Counter(t.tensor_type.name for t in reader.tensors)
    tensor_names = {t.name for t in reader.tensors}
    has_output_weight = "output.weight" in tensor_names

    config = AutoConfig.from_pretrained(str(hf_config_dir))
    archs = list(getattr(config, "architectures", []) or [])
    if len(archs) != 1:
        raise ValueError(f"Expected single architecture in {hf_config_dir}/config.json, got {archs}")
    hf_arch = archs[0]

    # When a quantized GGUF stores token_embd.weight and output.weight separately
    # (e.g., Q4_K vs Q6_K), untie in config so both retain their exact quantized weights.
    orig_tie = bool(getattr(config, "tie_word_embeddings", False))
    if has_output_weight and orig_tie:
        config.tie_word_embeddings = False
        effective_tied = False
    else:
        effective_tied = orig_tie and not has_output_weight

    if hf_arch == "GPTNeoXForCausalLM":
        sd = _map_gptneox_tensors(reader, config)
        head_key = "embed_out.weight"
    elif hf_arch == "Glm4MoeForCausalLM":
        sd = _map_glm4_moe_tensors(reader, config)
        head_key = "lm_head.weight"
    else:
        raise ValueError(f"Unsupported architecture {hf_arch} (gguf arch={gguf_arch})")

    model = AutoModelForCausalLM.from_config(config).to(dtype=torch.float32)

    # Check exact parameter shape & coverage before loading.
    param_shapes = {name: tuple(p.shape) for name, p in model.named_parameters()}
    expected_keys = set(param_shapes.keys())
    if effective_tied and head_key in expected_keys and head_key not in sd:
        expected_keys.remove(head_key)

    sd_keys = set(sd.keys())
    missing = sorted(expected_keys - sd_keys)
    # In Glm4Moe/GPTNeoX, e_score_correction_bias may be a buffer rather than parameter.
    buffer_names = {name for name, _ in model.named_buffers()}
    unexpected = sorted(k for k in (sd_keys - set(param_shapes.keys())) if k not in buffer_names)
    if missing:
        raise ValueError(f"Missing parameters when loading {gguf_path}: {missing[:10]} (total {len(missing)})")
    if unexpected:
        raise ValueError(f"Unexpected tensors when loading {gguf_path}: {unexpected[:10]} (total {len(unexpected)})")

    for k, v in sd.items():
        if k in param_shapes and tuple(v.shape) != param_shapes[k]:
            raise ValueError(
                f"Shape mismatch for {k}: GGUF dequantized {tuple(v.shape)} vs model {param_shapes[k]}"
            )

    load_res = model.load_state_dict(sd, strict=False)
    bad_unexpected = [k for k in load_res.unexpected_keys]
    bad_missing = [k for k in load_res.missing_keys if not (effective_tied and k == head_key)]
    # Ignore non-persistent causal masks/inv_freq buffers if any are absent from GGUF.
    bad_missing = [k for k in bad_missing if k in param_shapes]
    if bad_unexpected or bad_missing:
        raise ValueError(f"state_dict load error: missing={bad_missing[:10]}, unexpected={bad_unexpected[:10]}")

    if effective_tied:
        model.tie_weights()

    model.to(device=device, dtype=dtype)
    model.eval()

    file_bytes = gguf_path.stat().st_size
    info = {
        "path": str(gguf_path),
        "bytes": file_bytes,
        "mb": round(file_bytes / (1024.0 ** 2), 3),
        "gguf_arch": gguf_arch,
        "hf_arch": hf_arch,
        "n_tensors": len(reader.tensors),
        "tensor_type_counts": dict(sorted(type_counts.items())),
        "config_tie_word_embeddings": orig_tie,
        "has_output_weight_tensor": has_output_weight,
        "tied_embeddings_effective": effective_tied,
    }
    return model, info


def _import_diagnostico_transferencia(repo: Path):
    tools_dir = repo / "evals" / "bpb_heldout" / "tools"
    if not tools_dir.is_dir():
        raise FileNotFoundError(f"parametro-golfo tools dir not found: {tools_dir}")
    if str(tools_dir) not in sys.path:
        sys.path.insert(0, str(tools_dir))
    import diagnostico_transferencia as dt  # type: ignore

    return dt


def _parse_dtype(dtype_str: str) -> torch.dtype:
    table = {
        "fp32": torch.float32,
        "float32": torch.float32,
        "fp16": torch.float16,
        "float16": torch.float16,
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
    }
    key = dtype_str.lower()
    if key not in table:
        raise ValueError(f"Unsupported --dtype {dtype_str!r}; choose from {sorted(table)}")
    return table[key]


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Dequantize a GGUF model to PyTorch and run oficial BPB v1.2 + FLORES-200 evaluation"
    )
    p.add_argument("--gguf", required=True, help="Path to input .gguf file")
    p.add_argument("--hf-config-dir", required=True, help="Source HF checkpoint directory with config.json")
    p.add_argument("--repo", required=True, help="Path to parametro-golfo repository")
    p.add_argument("--flores-dir", default=None, help="Path to local FLORES-200 devtest directory (optional)")
    p.add_argument("--out", required=True, help="Output JSON path")
    p.add_argument("--batch-size", type=int, default=4, help="Evaluation batch size")
    p.add_argument("--dtype", default="fp32", help="Evaluation dtype: fp32|fp16|bf16 (default: fp32)")
    p.add_argument("--device", default=None, help="Device: cuda|cpu (default: cuda if available)")
    p.add_argument("--max-len", type=int, default=1000, help="Context window length (default: 1000)")
    p.add_argument("--prefix-token-id", type=int, default=1, help="Prefix BOS/EOS token ID (default: 1)")
    p.add_argument("--limite-docs", type=int, default=None, help="Optional document limit per language for smoke tests")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)
    repo = Path(args.repo)
    dt = _import_diagnostico_transferencia(repo)
    from tokenizers import Tokenizer

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = _parse_dtype(args.dtype)

    print(f"Dequantizing GGUF: {args.gguf} (config={args.hf_config_dir}) -> {device} ({args.dtype})", flush=True)
    model, gguf_info = load_model_from_gguf(args.gguf, args.hf_config_dir, device=device, dtype=dtype)
    print(
        f"Loaded {gguf_info['hf_arch']} | {gguf_info['mb']:.3f} MiB | "
        f"types={gguf_info['tensor_type_counts']} | tied={gguf_info['tied_embeddings_effective']}",
        flush=True,
    )

    frozen = dt.cargar_manifiesto(repo)
    tok = Tokenizer.from_file(str(repo / "tokenizer" / "spanislm-16k-baseline" / "tokenizer.json"))
    byte_len = dt.tabla_bytes_token(tok)
    model_max_len = dt._resolver_max_len_modelo(model.config)
    if model_max_len is not None and model_max_len < args.max_len:
        raise ValueError(f"Model max_len={model_max_len} < --max-len={args.max_len}")

    examen = dt.evaluar_examen_2x2(
        model=model,
        repo=repo,
        tok=tok,
        byte_len=byte_len,
        max_len=args.max_len,
        prefix_token_id=args.prefix_token_id,
        batch_size=args.batch_size,
        device=device,
        limite_docs=args.limite_docs,
    )
    dt._imprimir_resumen_examen(examen)

    salida: Dict[str, Any] = {
        "modelo": str(args.gguf),
        "hf_config_dir": str(args.hf_config_dir),
        "version_examen": frozen.get("version"),
        "max_seq_len": args.max_len,
        "model_max_len": model_max_len,
        "prefix_token_id": args.prefix_token_id,
        "dtype": args.dtype,
        "trust_remote_code": False,
        "limite_docs": args.limite_docs,
        "gguf_bytes": gguf_info["bytes"],
        "gguf_mb": gguf_info["mb"],
        "tensor_type_counts": gguf_info["tensor_type_counts"],
        "gguf_info": gguf_info,
        "examen": examen,
    }

    if args.flores_dir:
        flores = dt.evaluar_flores(
            model=model,
            tok=tok,
            byte_len=byte_len,
            flores_dir=args.flores_dir,
            flores_cache=None,
            max_len=args.max_len,
            prefix_token_id=args.prefix_token_id,
            batch_size=args.batch_size,
            device=device,
            limite_docs=args.limite_docs,
        )
        salida["flores"] = flores
        if flores["bpb_ponderado"] is not None:
            print(f"FLORES-200 BPB ponderado: {flores['bpb_ponderado']:.4f}", flush=True)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(salida, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"JSON guardado en {out_path}", flush=True)


if __name__ == "__main__":
    main()
