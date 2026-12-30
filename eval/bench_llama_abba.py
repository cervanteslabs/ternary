"""Same-session interleaved ABBA CPU benchmark harness for llama-bench.

Runs ``(0, 1, ..., k-1, k-1, ..., 1, 0)`` repeated ``R`` rounds so thermal and
background drift cancel symmetrically across models. Captures prefill (``pp512``),
batch-1 decode (``tg128``), peak RSS (via ``/usr/bin/time -v`` when available),
and exact GGUF file size in MB.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import statistics
import subprocess
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

RSS_RE = re.compile(r"Maximum resident set size \(kbytes\):\s*(\d+)")


def _parse_model_spec(spec: str) -> Tuple[str, Path]:
    if "=" in spec:
        label, path_str = spec.split("=", 1)
        return label.strip(), Path(path_str.strip())
    p = Path(spec.strip())
    return p.stem, p


def _summarize_values(vals: List[float]) -> Dict[str, float]:
    if not vals:
        return {"n": 0}
    return {
        "n": len(vals),
        "median": round(float(statistics.median(vals)), 3),
        "mean": round(float(statistics.mean(vals)), 3),
        "std": round(float(statistics.stdev(vals)) if len(vals) > 1 else 0.0, 3),
        "min": round(float(min(vals)), 3),
        "max": round(float(max(vals)), 3),
    }


def _find_llama_bench(explicit: Optional[str], llama_dir: Optional[str]) -> str:
    if explicit:
        return explicit
    search_dirs: List[Path] = []
    if llama_dir:
        search_dirs.append(Path(llama_dir))
    env_dir = os.environ.get("LLAMA_CPP_DIR")
    if env_dir:
        search_dirs.append(Path(env_dir))
    for base in search_dirs:
        for rel in ("build/bin/llama-bench", "bin/llama-bench", "llama-bench"):
            cand = base / rel
            if cand.exists():
                return str(cand)
    found = shutil.which("llama-bench")
    if found:
        return found
    raise FileNotFoundError(
        "Could not locate llama-bench. Pass --llama-bench / --llama-dir or set LLAMA_CPP_DIR."
    )


def _extract_bench_tps(stdout_text: str, n_prompt: int, n_gen: int) -> Tuple[Optional[float], Optional[float]]:
    pp_tps = None
    tg_tps = None
    text = stdout_text.strip()
    if not text:
        return None, None
    # llama-bench -o json outputs a JSON array (possibly preceded by log lines)
    start_idx = text.find("[")
    end_idx = text.rfind("]")
    if start_idx == -1 or end_idx == -1 or end_idx <= start_idx:
        return None, None
    rows = json.loads(text[start_idx : end_idx + 1])
    for row in rows:
        np_val = int(row.get("n_prompt", 0))
        ng_val = int(row.get("n_gen", 0))
        avg_ts = float(row.get("avg_ts", 0.0))
        if np_val == n_prompt and ng_val == 0:
            pp_tps = avg_ts
        elif ng_val == n_gen and np_val == 0:
            tg_tps = avg_ts
    return pp_tps, tg_tps


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Interleaved ABBA CPU llama-bench runner")
    p.add_argument(
        "--models",
        nargs="+",
        required=True,
        help="Model GGUF specs as path or label=path (at least 2 for ABBA)",
    )
    p.add_argument("--out-dir", required=True, help="Output directory for raw logs and abba_summary.json")
    p.add_argument("--rounds", "--repeats", dest="rounds", type=int, default=3, help="Number of ABBA rounds (each runs forward+reverse)")
    p.add_argument("--prompt", type=int, default=512, help="Prefill length (-p)")
    p.add_argument("--gen", type=int, default=128, help="Decode length (-n)")
    p.add_argument("--threads", type=int, default=max(os.cpu_count() or 1, 1), help="CPU threads (-t)")
    p.add_argument("--llama-bench", default=None, help="Explicit path to llama-bench")
    p.add_argument("--llama-dir", default=None, help="Path to llama.cpp dir")
    p.add_argument("--warmup", action="store_true", help="Run one unrecorded warmup per model before ABBA")
    return p.parse_args()


def _run_once(
    bench_bin: str,
    model_path: Path,
    prompt: int,
    gen: int,
    threads: int,
    time_bin: Optional[str],
) -> Dict[str, object]:
    bench_cmd = [
        bench_bin,
        "-m",
        str(model_path),
        "-p",
        str(prompt),
        "-n",
        str(gen),
        "-t",
        str(threads),
        "-r",
        "1",
        "-o",
        "json",
    ]
    cmd = [time_bin, "-v"] + bench_cmd if time_bin else bench_cmd
    t0 = time.perf_counter()
    res = subprocess.run(cmd, check=False, text=True, capture_output=True)
    wall_s = time.perf_counter() - t0
    if res.returncode != 0:
        raise RuntimeError(f"llama-bench failed (rc={res.returncode}): {res.stderr}")

    pp_tps, tg_tps = _extract_bench_tps(res.stdout, prompt, gen)
    rss_mb = None
    m_rss = RSS_RE.search(res.stderr)
    if m_rss:
        rss_mb = round(int(m_rss.group(1)) / 1024.0, 3)

    return {
        "wall_s": round(wall_s, 3),
        "pp_tps": pp_tps,
        "tg_tps": tg_tps,
        "rss_mb": rss_mb,
        "stdout": res.stdout,
        "stderr": res.stderr,
    }


def main() -> None:
    args = parse_args()
    models = [_parse_model_spec(s) for s in args.models]
    for label, path in models:
        if not path.exists():
            raise FileNotFoundError(f"GGUF model not found for {label!r}: {path}")

    out_dir = Path(args.out_dir)
    raw_dir = out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    bench_bin = _find_llama_bench(args.llama_bench, args.llama_dir)
    time_bin = "/usr/bin/time" if Path("/usr/bin/time").exists() else None

    if args.warmup:
        for label, path in models:
            print(f"WARMUP: {label}", flush=True)
            _run_once(bench_bin, path, args.prompt, args.gen, args.threads, time_bin)

    # Interleaved ABBA schedule: forward then reverse per round.
    indices = list(range(len(models)))
    schedule: List[Tuple[int, int]] = []
    for r in range(args.rounds):
        for idx in indices:
            schedule.append((r, idx))
        for idx in reversed(indices):
            schedule.append((r, idx))

    trials: List[Dict[str, object]] = []
    for trial_num, (round_idx, model_idx) in enumerate(schedule, start=1):
        label, path = models[model_idx]
        rec = _run_once(bench_bin, path, args.prompt, args.gen, args.threads, time_bin)
        raw_log = raw_dir / f"trial_{trial_num:03d}_r{round_idx}_{label}.log"
        raw_log.write_text(
            f"=== STDOUT ===\n{rec['stdout']}\n=== STDERR ===\n{rec['stderr']}\n",
            encoding="utf-8",
        )
        trial_entry = {
            "trial": trial_num,
            "round": round_idx,
            "label": label,
            "model_path": str(path),
            "pp_tps": rec["pp_tps"],
            "tg_tps": rec["tg_tps"],
            "rss_mb": rec["rss_mb"],
            "wall_s": rec["wall_s"],
            "raw_log": str(raw_log.name),
        }
        trials.append(trial_entry)
        print(json.dumps(trial_entry), flush=True)

    by_label: Dict[str, Dict[str, object]] = {}
    for label, path in models:
        m_trials = [t for t in trials if t["label"] == label]
        size_bytes = path.stat().st_size
        by_label[label] = {
            "model_path": str(path),
            "size_bytes": size_bytes,
            "size_mb": round(size_bytes / (1024.0 ** 2), 3),
            f"pp{args.prompt}_tps": _summarize_values([float(t["pp_tps"]) for t in m_trials if t["pp_tps"] is not None]),
            f"tg{args.gen}_tps": _summarize_values([float(t["tg_tps"]) for t in m_trials if t["tg_tps"] is not None]),
            "rss_mb": _summarize_values([float(t["rss_mb"]) for t in m_trials if t["rss_mb"] is not None]),
        }

    baseline_label = models[0][0]
    base_pp = by_label[baseline_label][f"pp{args.prompt}_tps"].get("median")
    base_tg = by_label[baseline_label][f"tg{args.gen}_tps"].get("median")
    base_sz = by_label[baseline_label]["size_mb"]
    for label, stats in by_label.items():
        m_pp = stats[f"pp{args.prompt}_tps"].get("median")
        m_tg = stats[f"tg{args.gen}_tps"].get("median")
        stats["vs_baseline"] = {
            "baseline": baseline_label,
            "pp_speedup": round(m_pp / base_pp, 4) if (m_pp and base_pp) else None,
            "tg_speedup": round(m_tg / base_tg, 4) if (m_tg and base_tg) else None,
            "size_ratio": round(stats["size_mb"] / base_sz, 4) if base_sz else None,
        }

    summary = {
        "protocol": "interleaved_abba",
        "rounds": args.rounds,
        "prompt": args.prompt,
        "gen": args.gen,
        "threads": args.threads,
        "time_bin_used": time_bin is not None,
        "schedule": [{"round": r, "label": models[i][0]} for r, i in schedule],
        "models": by_label,
        "trials": trials,
    }
    (out_dir / "abba_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary["models"], indent=2))


if __name__ == "__main__":
    main()
