"""Fair optimal-threshold Group-256 ternary PTQ baseline (block_tq2_0-native).

For every eligible linear layer (in_features % 256 == 0, excluding embeddings,
output head, and MoE routers), solves alternating L2 optimal ternary projection per
256-weight block, casts alpha* to FP16 first, and writes exact q * alpha_fp16 so
llama.cpp packs TQ2_0 losslessly.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from .quant_group256 import snap_group256_weights
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from quant_group256 import snap_group256_weights


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Optimal-L2 Group-256 ternary PTQ baseline")
    p.add_argument("--model", required=True, help="Input Hugging Face model directory")
    p.add_argument("--out", required=True, help="Output snapped HF model directory")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--iters", type=int, default=5, help="Alternating coordinate-descent iterations")
    p.add_argument("--grid", type=int, default=19, help="Threshold grid search points over [0.25, 1.15]*rms")
    p.add_argument("--out-dtype", choices=["float16", "float32"], default="float16")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    out_dtype = torch.float16 if args.out_dtype == "float16" else torch.float32

    t0 = time.perf_counter()
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float32)
    model.to(device)
    model.eval()

    stats = snap_group256_weights(
        model,
        out_dtype=out_dtype,
        scale_mode="l2_opt",
        l2_iters=args.iters,
        l2_grid=args.grid,
    )
    elapsed_s = time.perf_counter() - t0

    model.to("cpu")
    model.save_pretrained(out_dir, safe_serialization=True)
    try:
        tok = AutoTokenizer.from_pretrained(args.model)
        tok.save_pretrained(out_dir)
    except Exception as exc:
        stats["tokenizer_warning"] = str(exc)

    summary = {
        "method": "ptq_optimal_l2_group256_tq2_0",
        "source_model": str(args.model),
        "out_dir": str(out_dir),
        "device": str(device),
        "l2_iters": args.iters,
        "l2_grid": args.grid,
        "elapsed_s": round(elapsed_s, 3),
        **stats,
    }
    (out_dir / "ptq_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
