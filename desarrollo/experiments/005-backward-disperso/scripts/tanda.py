"""La tanda: 4 configuraciones x 3 semillas, 50M tokens cada run.

Uso: scripts/lanzar.sh 005-tanda uv run python experiments/005-backward-disperso/scripts/tanda.py
Se puede relanzar: los runs terminados se saltan y los cortados se reanudan.
Deja la tabla en runs/005-backward-disperso/resumen.md.
"""
import json
import subprocess
from pathlib import Path

CONFIG = "experiments/005-backward-disperso/configs/25m.yaml"
RUNS = Path("runs/005-backward-disperso")
SEMILLAS = (0, 1, 2)
# (número, modo, s, r, target)
TANDA = [
    (2, "ternary", "dense", 1.0, "weight"),
    (4, "ternary", "topk_token", 0.10, "weight"),
    (7, "ternary", "topk_unified", 0.10, "weight"),
    (12, "ternary", "topk_unified", 0.10, "both"),
]


def correr(num, mode, s, r, target, seed):
    tag = f"n{num:02d}"
    nombre = f"p25m-{mode}-s{seed}-{tag}"
    previas = [c for c in [RUNS / nombre, *(RUNS / f"{nombre}-{i}" for i in range(2, 10))] if c.exists()]
    if not any((c / "eval.json").exists() for c in previas):
        if previas and (previas[-1] / "state.pt").exists():
            cmd = ["uv", "run", "slm-train", "--resume", str(previas[-1])]
        else:
            sets = [f"model.s={s}", f"model.r={r}", f"model.target={target}", f"train.seed={seed}"]
            if mode == "fp":
                sets.append("train.lr=0.001")
            cmd = ["uv", "run", "slm-train", CONFIG, "--mode", mode, "--tag", tag, "--set", *sets]
        print(f"\n=== {nombre}", flush=True)
        subprocess.run(cmd)


def resumen():
    lineas = ["# 005", "", "| n | modo | s | r | target | seed | loss final | loss mín (log) | s |",
              "|---" * 9 + "|"]
    for seed in SEMILLAS:
        for num, mode, s, r, target in TANDA:
            base = f"p25m-{mode}-s{seed}-n{num:02d}"
            run = next((c for c in sorted(RUNS.glob(f"{base}*"), reverse=True) if (c / "eval.json").exists()), None)
            if run is None:
                continue
            ev = json.loads((run / "eval.json").read_text())
            minima = min(json.loads(l)["val_loss"] for l in (run / "metrics.jsonl").read_text().splitlines())
            lineas.append(f"| {num} | {mode} | {s} | {r} | {target} | {seed} | {ev['splits']['val']['loss']:.4f} "
                          f"| {minima:.4f} | {ev.get('train_seconds')} |")
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "resumen.md").write_text("\n".join(lineas) + "\n")


def main():
    for seed in SEMILLAS:  # una semilla entera antes de la siguiente
        for fila in TANDA:
            correr(*fila, seed)
            resumen()


if __name__ == "__main__":
    main()
