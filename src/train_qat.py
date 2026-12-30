"""Unified SubLN-free Group-256 ternary QAT and FP16/BF16 control trainer.

Supports both ``GPTNeoXForCausalLM`` and ``Glm4MoeForCausalLM`` under strict sequential
parquet shard streaming (zero shuffling), memory-efficient chunked Top-K+Tail KL
distillation, 8-bit AdamW, and native snapped Hugging Face export for lossless
``block_tq2_0`` GGUF packing.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple

import pyarrow as pa
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from .distill_loss import chunked_topk_tail_kl_ce
    from .quant_group256 import (
        set_crystallization_lambda,
        unwrap_and_snap_for_export,
        wrap_model_group256,
    )
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from distill_loss import chunked_topk_tail_kl_ce
    from quant_group256 import (
        set_crystallization_lambda,
        unwrap_and_snap_for_export,
        wrap_model_group256,
    )

TOKEN_COL_CANDIDATES = ("input_ids", "tokens", "ids", "token_ids")


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _detect_token_column(schema: pa.Schema) -> str:
    for name in TOKEN_COL_CANDIDATES:
        if name in schema.names:
            return name
    for field in schema:
        if pa.types.is_list(field.type) or pa.types.is_large_list(field.type):
            return field.name
    raise ValueError(
        f"Could not detect token ID list column in parquet schema: {schema.names}"
    )


def iter_parquet_rows(
    data_dir: Path,
    start_row: int,
    num_rows: int,
    batch_size: int = 256,
) -> Iterator[List[int]]:
    """Yield token-ID sequences strictly sequentially from sorted parquet shards.

    Skips shards and row groups preceding ``start_row`` without loading them.
    If ``num_rows < 0``, streams until the end of available shards.
    """
    shards = sorted(data_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No .parquet shards found in {data_dir}")

    global_offset = 0
    yielded = 0
    target_end = None if num_rows < 0 else start_row + num_rows

    for shard in shards:
        pf = pq.ParquetFile(shard)
        shard_rows = pf.metadata.num_rows
        if global_offset + shard_rows <= start_row:
            global_offset += shard_rows
            continue

        col_name = _detect_token_column(pf.schema_arrow)
        for rg_idx in range(pf.metadata.num_row_groups):
            rg_rows = pf.metadata.row_group(rg_idx).num_rows
            if global_offset + rg_rows <= start_row:
                global_offset += rg_rows
                continue

            table = pf.read_row_group(rg_idx, columns=[col_name])
            col = table.column(0)
            local_start = max(0, start_row - global_offset)
            local_end = rg_rows
            if target_end is not None:
                local_end = min(local_end, target_end - global_offset)

            if local_end > local_start:
                sliced = col.slice(local_start, local_end - local_start)
                # Convert in chunks to keep transient Python memory small.
                for chunk_start in range(0, len(sliced), batch_size):
                    chunk = sliced.slice(chunk_start, batch_size).to_pylist()
                    for row in chunk:
                        yield row
                        yielded += 1
                        if num_rows >= 0 and yielded >= num_rows:
                            return

            global_offset += rg_rows
            if target_end is not None and global_offset >= target_end:
                return


def _pad_or_truncate(seq: List[int], seq_len: int, pad_id: int) -> List[int]:
    if len(seq) >= seq_len:
        return seq[:seq_len]
    return seq + [pad_id] * (seq_len - len(seq))


def get_backbone_and_lm_head(model: nn.Module) -> Tuple[nn.Module, nn.Linear]:
    """Return ``(base_transformer, lm_head)`` for GPTNeoX, Glm4Moe, and standard CausalLMs."""
    if hasattr(model, "gpt_neox") and hasattr(model, "embed_out"):
        return model.gpt_neox, model.embed_out
    if hasattr(model, "model") and hasattr(model, "lm_head"):
        return model.model, model.lm_head
    base = model.get_base_model() if hasattr(model, "get_base_model") else model.base_model
    lm_head = model.get_output_embeddings()
    if lm_head is None:
        raise ValueError(f"Could not locate lm_head/embed_out on {type(model).__name__}")
    return base, lm_head


def keep_sensitive_modules_fp32(model: nn.Module) -> Dict[str, int]:
    """Cast norms, MoE router gates, and ``e_score_correction_bias`` buffers to FP32."""
    norm_tensors = 0
    router_tensors = 0
    for name, mod in model.named_modules():
        cls_name = type(mod).__name__.lower()
        if "norm" in cls_name:
            mod.to(dtype=torch.float32)
            norm_tensors += 1
        elif (
            "router" in cls_name
            or name == "mlp.gate"
            or name.endswith(".mlp.gate")
        ):
            mod.to(dtype=torch.float32)
            router_tensors += 1
        if hasattr(mod, "e_score_correction_bias"):
            buf = getattr(mod, "e_score_correction_bias")
            if isinstance(buf, torch.Tensor) and buf.dtype != torch.float32:
                mod.register_buffer("e_score_correction_bias", buf.to(torch.float32))
                router_tensors += 1
    return {"norm_modules_fp32": norm_tensors, "router_modules_fp32": router_tensors}


def estimate_active_params(model: nn.Module) -> Tuple[int, int]:
    """Return ``(total_params, approx_active_params_per_token)``."""
    total = sum(p.numel() for p in model.parameters())
    cfg = getattr(model, "config", None)
    if cfg is None or not hasattr(cfg, "n_routed_experts") or not hasattr(cfg, "num_experts_per_tok"):
        return int(total), int(total)

    routed_params = 0
    for name, p in model.named_parameters():
        if ".mlp.experts." in name:
            routed_params += p.numel()
    n_routed = max(int(cfg.n_routed_experts), 1)
    k_active = min(int(cfg.num_experts_per_tok), n_routed)
    inactive = routed_params * (n_routed - k_active) / n_routed
    return int(total), int(round(total - inactive))


def get_lr(step: int, total_steps: int, base_lr: float, warmup_frac: float, min_lr_ratio: float) -> float:
    warmup_steps = max(1, int(total_steps * warmup_frac)) if warmup_frac > 0.0 else 0
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(warmup_steps)
    if total_steps <= warmup_steps:
        return base_lr
    progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
    progress = min(max(progress, 0.0), 1.0)
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _resolve_dtypes(dtype_arg: str, param_dtype_arg: str, device: torch.device) -> Tuple[torch.dtype, torch.dtype]:
    if dtype_arg == "auto":
        if device.type == "cuda":
            amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            amp_dtype = torch.float32
    else:
        amp_dtype = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }[dtype_arg]

    if param_dtype_arg == "auto":
        param_dtype = torch.float32
    else:
        param_dtype = {
            "fp16": torch.float16,
            "bf16": torch.bfloat16,
            "fp32": torch.float32,
        }[param_dtype_arg]
    return amp_dtype, param_dtype


def _build_optimizer(model: nn.Module, optim_name: str, lr: float, weight_decay: float):
    decay_params = []
    no_decay_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name.lower() or "bias" in name.lower() or name.endswith(".mlp.gate.weight"):
            no_decay_params.append(p)
        else:
            decay_params.append(p)
    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    if optim_name == "adamw8bit":
        try:
            import bitsandbytes as bnb

            return bnb.optim.AdamW8bit(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize bitsandbytes AdamW8bit ({exc}); pass --optim adamw to fall back."
            ) from exc
    return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), eps=1e-8)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Group-256 ternary QAT / FP16-BF16 control trainer")
    p.add_argument("--model", required=True, help="Input HF checkpoint directory")
    p.add_argument("--teacher", default=None, help="Teacher HF checkpoint (defaults to --model when --kl-weight > 0)")
    p.add_argument("--tokenizer", default=None, help="Tokenizer directory (defaults to --model)")
    p.add_argument("--data-dir", required=True, help="Directory with sorted training .parquet shards")
    p.add_argument("--out-dir", required=True, help="Output directory for ck_final/, resumen.json, log.jsonl")

    p.add_argument("--mode", choices=["qat_group256", "fp16_control", "bf16_control"], default="qat_group256")
    p.add_argument("--scale-mode", choices=["absmean", "l2_opt"], default="absmean")
    p.add_argument("--l2-iters", type=int, default=5)
    p.add_argument("--lam-warmup-frac", type=float, default=0.30)
    p.add_argument("--out-dtype", choices=["float16", "float32"], default="float16")

    p.add_argument("--start-row", type=int, default=0)
    p.add_argument("--num-rows", type=int, default=-1, help="Number of sequential rows (-1 for all remaining)")
    p.add_argument("--seq-len", type=int, default=1024)
    p.add_argument("--batch-size", type=int, default=1)
    p.add_argument("--grad-accum", type=int, default=16)
    p.add_argument("--pasos", type=int, default=0, help="Optional smoke-test cap on optimizer steps (0 = full run)")

    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--min-lr-ratio", type=float, default=0.1)
    p.add_argument("--warmup-frac", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.01)
    p.add_argument("--max-grad-norm", type=float, default=1.0)

    p.add_argument("--kl-weight", type=float, default=0.0)
    p.add_argument("--kl-topk", type=int, default=64)
    p.add_argument("--kl-temp", type=float, default=1.0)
    p.add_argument("--chunk-tokens", type=int, default=256)
    p.add_argument("--teacher-cpu-offload", action="store_true")

    p.add_argument("--dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    p.add_argument("--param-dtype", choices=["auto", "fp32", "fp16", "bf16"], default="auto")
    p.add_argument("--optim", choices=["adamw8bit", "adamw"], default="adamw8bit")
    p.add_argument("--grad-ckpt", action="store_true")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-every", type=int, default=0)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "log.jsonl"

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    amp_dtype, param_dtype = _resolve_dtypes(args.dtype, args.param_dtype, device)
    if args.mode == "fp16_control" and args.dtype == "auto" and device.type == "cuda":
        amp_dtype = torch.float16
    elif args.mode == "bf16_control" and args.dtype == "auto" and device.type == "cuda":
        amp_dtype = torch.bfloat16

    tok_src = args.tokenizer or args.model
    tokenizer = None
    pad_id = 0
    try:
        tokenizer = AutoTokenizer.from_pretrained(tok_src)
        if tokenizer.pad_token_id is not None:
            pad_id = int(tokenizer.pad_token_id)
        elif tokenizer.eos_token_id is not None:
            pad_id = int(tokenizer.eos_token_id)
    except Exception:
        pad_id = 0

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=param_dtype)
    model.to(device)
    fp32_keep_info = keep_sensitive_modules_fp32(model)
    total_params, active_params = estimate_active_params(model)

    wrap_summary = None
    if args.mode == "qat_group256":
        wrap_summary = wrap_model_group256(
            model, scale_mode=args.scale_mode, l2_iters=args.l2_iters, lam=0.0
        )
        # Drop verbose name lists when printing stdout summary later.
        if wrap_summary["non_256_linear_layers"]:
            print(
                f"WARNING: {len(wrap_summary['non_256_linear_layers'])} linear layers have in_features % 256 != 0",
                file=sys.stderr,
            )

    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    model.train()
    base_model, lm_head = get_backbone_and_lm_head(model)

    teacher_base = None
    teacher_lm_head_w = None
    teacher_lm_head_b = None
    teacher_device = torch.device("cpu") if args.teacher_cpu_offload else device
    if args.kl_weight > 0.0:
        teacher_src = args.teacher or args.model
        teacher_dtype = torch.float16 if teacher_device.type == "cuda" else torch.float32
        teacher_model = AutoModelForCausalLM.from_pretrained(teacher_src, torch_dtype=teacher_dtype)
        teacher_model.to(teacher_device)
        teacher_model.eval()
        for p in teacher_model.parameters():
            p.requires_grad_(False)
        teacher_base, teacher_lm_head = get_backbone_and_lm_head(teacher_model)
        # Keep teacher lm_head weights on the loss device for fast chunked KL.
        teacher_lm_head_w = teacher_lm_head.weight.detach().to(device=device, dtype=teacher_dtype)
        teacher_lm_head_b = (
            teacher_lm_head.bias.detach().to(device=device, dtype=teacher_dtype)
            if teacher_lm_head.bias is not None
            else None
        )

    optimizer = _build_optimizer(model, args.optim, args.lr, args.weight_decay)
    use_scaler = amp_dtype == torch.float16 and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    rows_per_step = args.batch_size * args.grad_accum
    if args.pasos > 0:
        planned_steps = args.pasos
    elif args.num_rows > 0:
        planned_steps = max(1, math.ceil(args.num_rows / rows_per_step))
    else:
        planned_steps = 1  # updated dynamically if num_rows == -1

    row_iter = iter_parquet_rows(Path(args.data_dir), args.start_row, args.num_rows)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    t_start = time.perf_counter()
    rows_consumed = 0
    tokens_consumed = 0
    opt_step = 0
    last_metrics = {"ce_loss": 0.0, "kl_loss": 0.0, "total_loss": 0.0}
    lam_warmup_steps = max(1, int(planned_steps * args.lam_warmup_frac)) if args.lam_warmup_frac > 0.0 else 0

    with log_path.open("w", encoding="utf-8") as log_f:
        exhausted = False
        while not exhausted:
            if args.pasos > 0 and opt_step >= args.pasos:
                break

            lam = 1.0
            if args.mode == "qat_group256":
                lam = 1.0 if lam_warmup_steps == 0 else min(1.0, float(opt_step + 1) / float(lam_warmup_steps))
                set_crystallization_lambda(model, lam)

            lr_cur = get_lr(opt_step, planned_steps, args.lr, args.warmup_frac, args.min_lr_ratio)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_cur

            optimizer.zero_grad(set_to_none=True)
            accum_ce = 0.0
            accum_kl = 0.0
            accum_tot = 0.0
            accum_micro = 0
            step_tokens = 0
            step_t0 = time.perf_counter()

            for _ in range(args.grad_accum):
                batch_seqs: List[List[int]] = []
                for _b in range(args.batch_size):
                    try:
                        raw_row = next(row_iter)
                    except StopIteration:
                        exhausted = True
                        break
                    seq = _pad_or_truncate(list(raw_row), args.seq_len, pad_id)
                    batch_seqs.append(seq)
                    rows_consumed += 1
                    step_tokens += len(seq)

                if not batch_seqs:
                    break

                x = torch.tensor(batch_seqs, dtype=torch.long, device=device)
                labels = x[:, 1:].contiguous()
                # Ignore padded tail positions beyond real content? Keep pad_id masked if pad != eos.
                if tokenizer is not None and tokenizer.pad_token_id is not None and tokenizer.pad_token_id != tokenizer.eos_token_id:
                    labels = labels.masked_fill(labels == pad_id, -100)

                use_autocast = amp_dtype in (torch.float16, torch.bfloat16) and device.type == "cuda"
                with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_autocast):
                    s_out = base_model(input_ids=x, use_cache=False)
                    s_hidden = s_out.last_hidden_state[:, :-1, :]

                t_hidden = None
                if teacher_base is not None:
                    with torch.no_grad():
                        x_t = x.to(teacher_device) if teacher_device != device else x
                        t_autocast = teacher_device.type == "cuda" and teacher_dtype in (torch.float16, torch.bfloat16)
                        with torch.amp.autocast(device_type=teacher_device.type, dtype=teacher_dtype, enabled=t_autocast):
                            t_out = teacher_base(input_ids=x_t, use_cache=False)
                        t_hidden = t_out.last_hidden_state[:, :-1, :].to(device=device)

                loss, metrics = chunked_topk_tail_kl_ce(
                    student_hidden=s_hidden,
                    student_lm_head_weight=lm_head.weight,
                    student_lm_head_bias=lm_head.bias,
                    labels=labels,
                    teacher_hidden=t_hidden,
                    teacher_lm_head_weight=teacher_lm_head_w,
                    teacher_lm_head_bias=teacher_lm_head_b,
                    kl_weight=args.kl_weight,
                    kl_topk=args.kl_topk,
                    kl_temp=args.kl_temp,
                    chunk_tokens=args.chunk_tokens,
                )
                scaled_loss = loss / float(args.grad_accum)
                if use_scaler:
                    scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()

                accum_ce += metrics["ce_loss"]
                accum_kl += metrics["kl_loss"]
                accum_tot += metrics["total_loss"]
                accum_micro += 1

            if accum_micro == 0:
                break

            if use_scaler:
                scaler.unscale_(optimizer)
            grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm).item())
            if use_scaler:
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()

            tokens_consumed += step_tokens
            opt_step += 1
            step_s = max(time.perf_counter() - step_t0, 1e-9)
            last_metrics = {
                "ce_loss": accum_ce / accum_micro,
                "kl_loss": accum_kl / accum_micro,
                "total_loss": accum_tot / accum_micro,
            }

            if opt_step == 1 or opt_step % max(args.log_every, 1) == 0 or (args.pasos > 0 and opt_step == args.pasos):
                rec = {
                    "step": opt_step,
                    "total_steps": planned_steps,
                    "lr": lr_cur,
                    "lam": lam if args.mode == "qat_group256" else 0.0,
                    "ce_loss": round(last_metrics["ce_loss"], 6),
                    "kl_loss": round(last_metrics["kl_loss"], 6),
                    "total_loss": round(last_metrics["total_loss"], 6),
                    "grad_norm": round(grad_norm, 6),
                    "tokens": tokens_consumed,
                    "tok_per_s": round(step_tokens / step_s, 1),
                    "step_s": round(step_s, 3),
                }
                log_f.write(json.dumps(rec) + "\n")
                log_f.flush()
                print(json.dumps(rec), flush=True)

            if args.save_every > 0 and opt_step % args.save_every == 0:
                ckpt_dir = out_dir / f"ck_step_{opt_step:06d}"
                ckpt_dir.mkdir(parents=True, exist_ok=True)
                torch.save(model.state_dict(), ckpt_dir / "model_state.pt")

    wall_clock_s = time.perf_counter() - t_start
    peak_vram_gb = (
        float(torch.cuda.max_memory_allocated(device)) / (1024.0 ** 3)
        if device.type == "cuda"
        else 0.0
    )
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    snap_summary = None
    out_dtype = torch.float16 if args.out_dtype == "float16" else torch.float32
    if args.mode == "qat_group256":
        model, snap_summary = unwrap_and_snap_for_export(
            model,
            out_dtype=out_dtype,
            snap_weights=True,
            scale_mode=args.scale_mode,
            l2_iters=args.l2_iters,
        )

    final_dir = out_dir / "ck_final"
    final_dir.mkdir(parents=True, exist_ok=True)
    model.to("cpu")
    model.save_pretrained(final_dir, safe_serialization=True)
    if tokenizer is not None:
        tokenizer.save_pretrained(final_dir)

    wrap_compact = None
    if wrap_summary is not None:
        wrap_compact = {
            k: v for k, v in wrap_summary.items() if k not in ("wrapped_names", "skipped_details")
        }

    resumen = {
        "mode": args.mode,
        "scale_mode": args.scale_mode if args.mode == "qat_group256" else None,
        "seed": args.seed,
        "source_model": str(args.model),
        "teacher_model": str(args.teacher or args.model) if args.kl_weight > 0.0 else None,
        "data_dir": str(args.data_dir),
        "start_row": args.start_row,
        "num_rows_requested": args.num_rows,
        "rows_consumed": rows_consumed,
        "seq_len": args.seq_len,
        "tokens_consumed": tokens_consumed,
        "optimizer_steps": opt_step,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "lr": args.lr,
        "min_lr_ratio": args.min_lr_ratio,
        "warmup_frac": args.warmup_frac,
        "lam_warmup_frac": args.lam_warmup_frac if args.mode == "qat_group256" else None,
        "kl_weight": args.kl_weight,
        "kl_topk": args.kl_topk if args.kl_weight > 0.0 else None,
        "kl_temp": args.kl_temp if args.kl_weight > 0.0 else None,
        "chunk_tokens": args.chunk_tokens,
        "amp_dtype": str(amp_dtype),
        "param_dtype": str(param_dtype),
        "out_dtype": args.out_dtype if args.mode == "qat_group256" else str(param_dtype),
        "optim": args.optim,
        "grad_ckpt": args.grad_ckpt,
        "teacher_cpu_offload": args.teacher_cpu_offload,
        "total_params": total_params,
        "approx_active_params": active_params,
        "approx_flops_6nt": int(6 * active_params * tokens_consumed),
        "gpu_name": gpu_name,
        "peak_vram_gb": round(peak_vram_gb, 4),
        "wall_clock_s": round(wall_clock_s, 3),
        "tok_per_s": round(tokens_consumed / max(wall_clock_s, 1e-9), 1),
        "final_loss": round(last_metrics["total_loss"], 6),
        "final_ce_loss": round(last_metrics["ce_loss"], 6),
        "final_kl_loss": round(last_metrics["kl_loss"], 6),
        "fp32_sensitive": fp32_keep_info,
        "wrap_summary": wrap_compact,
        "snap_summary": snap_summary,
    }
    (out_dir / "resumen.json").write_text(json.dumps(resumen, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(resumen, indent=2))


if __name__ == "__main__":
    main()
