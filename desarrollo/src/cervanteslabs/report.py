"""Tabla comparativa de runs. Uso: slm-report [runs/<experimento>]"""
import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", nargs="?", default="runs")
    args = ap.parse_args()
    results = [json.loads(p.read_text()) for p in sorted(Path(args.root).rglob("eval.json"))]
    if not results:
        raise SystemExit("No hay ningún eval.json todavía.")
    splits = sorted({s for r in results for s in r["splits"]})
    head = ["run", "params", "MB", *[s.removeprefix("test_") for s in splits], "min"]
    print("| " + " | ".join(head) + " |")
    print("|" + "---|" * len(head))
    for r in results:
        mb = r["MB_fp16"] if r["mode"] == "fp" else r["MB_ternario"]
        acc = [f"{100 * r['splits'][s]['exacto']:.1f}" if s in r["splits"] else "-" for s in splits]
        mins = f"{r['train_seconds'] / 60:.1f}" if "train_seconds" in r else "-"
        row = [r["run"], f"{r['params_total'] / 1e6:.2f}M", f"{mb:.2f}", *acc, mins]
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
