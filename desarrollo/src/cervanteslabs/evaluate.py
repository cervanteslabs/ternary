"""Evaluación de un run sobre todos los test_*.jsonl. Uso: slm-eval runs/<exp>/<run> [--precision bf16]"""
import argparse
import json
from pathlib import Path

import torch

from .checkpoint import load_run
from .config import PRECISIONES
from .quant import size_report
from .tasks import build_task, task_spec


def evaluate_run(run_dir, device, extra: dict | None = None, precision: str | None = None) -> dict:
    """Con una precisión distinta a la del run escribe en ficheros aparte, sin pisar eval.json."""
    run_dir = Path(run_dir)
    model, tok, ck = load_run(run_dir, device)
    own = ck.get("eval_precision", "fp32")
    precision = precision or own
    suffix = "" if precision == own else f"-{precision}"
    # Los checkpoints del código original no guardaban la tarea: la da la carpeta del experimento.
    spec = ck.get("task") or task_spec("auto", ck.get("experiment", run_dir.resolve().parent.name))
    task = build_task(spec, ck["data_dir"], tok, model.cfg.max_len)

    result = {"run": run_dir.name, "mode": ck["mode"], "task": spec, "precision": precision,
              **size_report(model), **(extra or {})}
    if ck["mode"] == "fp":
        result["MB_ternario"] = result["frac_ceros"] = None
    result["splits"] = task.evaluate(model, run_dir, precision, suffix)
    (run_dir / f"eval{suffix}.json").write_text(json.dumps(result, indent=2))
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir")
    ap.add_argument("--precision", choices=PRECISIONES)
    args = ap.parse_args()
    evaluate_run(args.run_dir, "cuda" if torch.cuda.is_available() else "cpu", precision=args.precision)


if __name__ == "__main__":
    main()
