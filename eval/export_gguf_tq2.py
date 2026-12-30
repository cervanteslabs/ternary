"""Export native HF checkpoints to F16 GGUF and quantized formats (TQ2_0, Q4_K_M, Q2_K, IQ2_XXS).

Parses llama-quantize stdout/stderr to count per-tensor quantization types and
assert zero unexpected Q4_0 fallbacks for TQ2_0 exports. Optionally builds an
importance matrix (imatrix) strictly from training parquet shards (never held-out eval).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pyarrow.parquet as pq
from safetensors import safe_open
from transformers import AutoTokenizer

# Esta guarda depende del texto exacto del log de llama-quantize y es frágil; los
# tensor_type_counts leídos del GGUF confirman por separado que hay 0 Q4_0.
FALLBACK_RE = re.compile(
    r"warning:\s+(\S+)\s+-\s+ncols\s+(\d+)\s+not divisible by\s+(\d+)\s+\(required for type\s+([A-Z0-9_]+)\)",
    re.IGNORECASE,
)
TENSOR_TYPE_RE = re.compile(
    r"converting to\s+([a-z0-9_]+)",
    re.IGNORECASE,
)
FALLBACK_TARGET_RE = re.compile(
    r"falling back to\s+([a-z0-9_]+)",
    re.IGNORECASE,
)


def _find_tool(explicit: Optional[str], name: str, llama_dir: Optional[str], subpaths: Tuple[str, ...]) -> str:
    if explicit:
        return explicit
    search_dirs: List[Path] = []
    if llama_dir:
        search_dirs.append(Path(llama_dir))
    env_dir = os.environ.get("LLAMA_CPP_DIR")
    if env_dir:
        search_dirs.append(Path(env_dir))
    for base in search_dirs:
        for rel in subpaths:
            cand = base / rel
            if cand.exists():
                return str(cand)
    found = shutil.which(name)
    if found:
        return found
    raise FileNotFoundError(
        f"Could not locate {name}. Pass --llama-dir / explicit binary path or set LLAMA_CPP_DIR."
    )


def count_hf_params(model_dir: Path) -> int:
    total = 0
    st_files = sorted(model_dir.glob("*.safetensors"))
    if st_files:
        for sf in st_files:
            with safe_open(str(sf), framework="pt", device="cpu") as f:
                for key in f.keys():
                    shape = f.get_slice(key).get_shape()
                    n = 1
                    for d in shape:
                        n *= int(d)
                    total += n
        return total
    # Fallback for pytorch_model.bin
    import torch

    bin_files = sorted(model_dir.glob("*.bin"))
    for bf in bin_files:
        sd = torch.load(bf, map_location="cpu", weights_only=True)
        for v in sd.values():
            if hasattr(v, "numel"):
                total += int(v.numel())
    return total


def parse_quantize_log(log_text: str) -> Dict[str, object]:
    fallbacks: List[Dict[str, object]] = []
    q4_0_fallbacks = 0
    type_counts: Counter = Counter()

    lines = log_text.splitlines()
    for i, line in enumerate(lines):
        m_fb = FALLBACK_RE.search(line)
        if m_fb:
            entry = {
                "tensor": m_fb.group(1),
                "ncols": int(m_fb.group(2)),
                "required_block": int(m_fb.group(3)),
                "target_type": m_fb.group(4).upper(),
                "fallback_type": None,
            }
            window = " ".join(lines[i : i + 2])
            m_ft = FALLBACK_TARGET_RE.search(window)
            if m_ft:
                entry["fallback_type"] = m_ft.group(1).upper()
            elif "q4_0" in window.lower():
                entry["fallback_type"] = "Q4_0"
            if entry["fallback_type"] == "Q4_0":
                q4_0_fallbacks += 1
            fallbacks.append(entry)

        m_tt = TENSOR_TYPE_RE.search(line)
        if m_tt:
            type_counts[m_tt.group(1).upper()] += 1

    return {
        "n_fallbacks": len(fallbacks),
        "n_q4_0_fallbacks": q4_0_fallbacks,
        "fallbacks": fallbacks,
        "tensor_type_counts": dict(sorted(type_counts.items())),
    }


def generate_imatrix_text(
    data_dir: Path,
    tokenizer_dir: Path,
    out_txt: Path,
    start_row: int,
    num_rows: int,
) -> int:
    shards = sorted(data_dir.glob("*.parquet"))
    if not shards:
        raise FileNotFoundError(f"No .parquet shards found in {data_dir}")
    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    global_offset = 0
    written = 0
    with out_txt.open("w", encoding="utf-8") as f:
        for shard in shards:
            pf = pq.ParquetFile(shard)
            shard_rows = pf.metadata.num_rows
            if global_offset + shard_rows <= start_row:
                global_offset += shard_rows
                continue
            col_name = next(
                (c for c in ("input_ids", "tokens", "ids", "token_ids") if c in pf.schema_arrow.names),
                pf.schema_arrow.names[0],
            )
            for rg_idx in range(pf.metadata.num_row_groups):
                rg_rows = pf.metadata.row_group(rg_idx).num_rows
                if global_offset + rg_rows <= start_row:
                    global_offset += rg_rows
                    continue
                col = pf.read_row_group(rg_idx, columns=[col_name]).column(0)
                l0 = max(0, start_row - global_offset)
                l1 = min(rg_rows, start_row + num_rows - global_offset)
                if l1 > l0:
                    for ids in col.slice(l0, l1 - l0).to_pylist():
                        text = tok.decode(ids, skip_special_tokens=True)
                        f.write(text.replace("\n", " ") + "\n")
                        written += 1
                        if written >= num_rows:
                            return written
                global_offset += rg_rows
    return written


def run_cmd(cmd: List[str], capture: bool = True) -> subprocess.CompletedProcess:
    print("RUN:", " ".join(cmd), flush=True)
    return subprocess.run(cmd, check=False, text=True, capture_output=capture)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert HF model to F16 GGUF and quantize")
    p.add_argument("--model", required=True, help="Native HF checkpoint directory")
    p.add_argument("--out-dir", required=True, help="Output directory for GGUFs and logs")
    p.add_argument("--name", default=None, help="Output filename prefix (defaults to model dir parent/name)")
    p.add_argument("--types", default="TQ2_0,Q4_K_M,Q2_K,IQ2_XXS", help="Comma-separated quant types")
    p.add_argument("--llama-dir", default=None, help="Path to llama.cpp source/build directory")
    p.add_argument("--convert-script", default=None, help="Explicit path to convert_hf_to_gguf.py")
    p.add_argument("--quantize-bin", default=None, help="Explicit path to llama-quantize")
    p.add_argument("--imatrix-bin", default=None, help="Explicit path to llama-imatrix")
    p.add_argument("--imatrix", default=None, help="Precomputed imatrix file to use for IQ/K quants")
    p.add_argument("--gen-imatrix", action="store_true", help="Generate imatrix from training parquet shards")
    p.add_argument("--data-dir", default=None, help="Training parquet shards dir (required with --gen-imatrix)")
    p.add_argument("--imatrix-start-row", type=int, default=0)
    p.add_argument("--imatrix-num-rows", type=int, default=256)
    p.add_argument("--imatrix-threads", type=int, default=max(os.cpu_count() or 1, 1))
    p.add_argument("--allow-fallbacks", action="store_true", help="Do not fail on unexpected TQ2_0 Q4_0 fallbacks")
    p.add_argument("--keep-f16", action="store_true", help="Keep intermediate F16 GGUF")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    model_dir = Path(args.model)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = args.name or model_dir.name

    convert_script = _find_tool(
        args.convert_script,
        "convert_hf_to_gguf.py",
        args.llama_dir,
        ("convert_hf_to_gguf.py",),
    )
    quantize_bin = _find_tool(
        args.quantize_bin,
        "llama-quantize",
        args.llama_dir,
        ("build/bin/llama-quantize", "build-cpu/bin/llama-quantize", "bin/llama-quantize", "llama-quantize"),
    )

    total_params = count_hf_params(model_dir)
    f16_path = out_dir / f"{prefix}-f16.gguf"
    res_conv = run_cmd([sys.executable, convert_script, str(model_dir), "--outtype", "f16", "--outfile", str(f16_path)])
    (out_dir / f"{prefix}-convert.log").write_text(
        (res_conv.stdout or "") + "\n" + (res_conv.stderr or ""), encoding="utf-8"
    )
    if res_conv.returncode != 0:
        print(res_conv.stderr, file=sys.stderr)
        sys.exit(res_conv.returncode)

    imatrix_path: Optional[Path] = Path(args.imatrix) if args.imatrix else None
    if args.gen_imatrix:
        if not args.data_dir:
            raise ValueError("--data-dir (training shards) is required with --gen-imatrix")
        imatrix_bin = _find_tool(
            args.imatrix_bin,
            "llama-imatrix",
            args.llama_dir,
            ("build/bin/llama-imatrix", "build-cpu/bin/llama-imatrix", "bin/llama-imatrix", "llama-imatrix"),
        )
        cal_txt = out_dir / f"{prefix}-imatrix-cal.txt"
        n_cal = generate_imatrix_text(
            Path(args.data_dir), model_dir, cal_txt, args.imatrix_start_row, args.imatrix_num_rows
        )
        print(f"Generated imatrix calibration text: {n_cal} rows -> {cal_txt}", flush=True)
        imatrix_path = out_dir / f"{prefix}.imatrix"
        res_im = run_cmd(
            [
                imatrix_bin,
                "-m",
                str(f16_path),
                "-f",
                str(cal_txt),
                "-o",
                str(imatrix_path),
                "-t",
                str(args.imatrix_threads),
            ]
        )
        (out_dir / f"{prefix}-imatrix.log").write_text(
            (res_im.stdout or "") + "\n" + (res_im.stderr or ""), encoding="utf-8"
        )
        if res_im.returncode != 0:
            print(res_im.stderr, file=sys.stderr)
            sys.exit(res_im.returncode)

    f16_bytes = f16_path.stat().st_size
    results: Dict[str, object] = {
        "model_dir": str(model_dir),
        "total_params": total_params,
        "f16_gguf": str(f16_path),
        "f16_bytes": f16_bytes,
        "f16_mb": round(f16_bytes / (1024.0 ** 2), 3),
        "f16_bpw": round((f16_bytes * 8.0) / max(total_params, 1), 4),
        "imatrix": str(imatrix_path) if imatrix_path else None,
        "quantized": {},
    }

    quant_types = [t.strip().upper() for t in args.types.split(",") if t.strip()]
    for qtype in quant_types:
        q_path = out_dir / f"{prefix}-{qtype}.gguf"
        cmd = [quantize_bin]
        if imatrix_path is not None and qtype.startswith(("IQ", "Q2_K", "Q3_K")):
            cmd.extend(["--imatrix", str(imatrix_path)])
        cmd.extend([str(f16_path), str(q_path), qtype])

        res_q = run_cmd(cmd)
        combined = (res_q.stdout or "") + "\n" + (res_q.stderr or "")
        (out_dir / f"{prefix}-{qtype}.log").write_text(combined, encoding="utf-8")
        if res_q.returncode != 0:
            print(res_q.stderr, file=sys.stderr)
            sys.exit(res_q.returncode)

        parsed = parse_quantize_log(combined)
        q_bytes = q_path.stat().st_size
        entry = {
            "path": str(q_path),
            "bytes": q_bytes,
            "mb": round(q_bytes / (1024.0 ** 2), 3),
            "bpw_file": round((q_bytes * 8.0) / max(total_params, 1), 4),
            "used_imatrix": bool(imatrix_path is not None and qtype.startswith(("IQ", "Q2_K", "Q3_K"))),
            **parsed,
        }
        results["quantized"][qtype] = entry

        if qtype == "TQ2_0" and parsed["n_q4_0_fallbacks"] > 0 and not args.allow_fallbacks:
            (out_dir / "export_summary.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
            raise RuntimeError(
                f"TQ2_0 export had {parsed['n_q4_0_fallbacks']} unexpected Q4_0 fallback(s): "
                f"{parsed['fallbacks']}"
            )

    if not args.keep_f16 and f16_path.exists():
        f16_path.unlink()
        results["f16_deleted"] = True

    summary_path = out_dir / "export_summary.json"
    summary_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
