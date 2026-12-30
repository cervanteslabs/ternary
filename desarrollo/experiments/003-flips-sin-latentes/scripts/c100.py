"""Tres variantes de C2 con el calendario de 500M, cortadas a 100M (paso 6100).

Referencia en ese paso (val parcial): C2 4,115 y B 3,975.
Uso: scripts/lanzar.sh 003-c100 uv run python experiments/003-flips-sin-latentes/scripts/c100.py
Deja la tabla en runs/003-flips-sin-latentes/c100.md.
"""
import json
import subprocess

import piloto
from c2 import C2, LR

VARIANTES = {"cupo-x3": "{flip_frac: 0.01}", "cupo-entre3": "{flip_frac: 0.001}",
             "memoria-256": "{flip_frac: 0.003, leak: 0.00390625}"}


def main():
    lineas = ["# C2 a 100M (C2: 4,115; B: 3,975)", "", "| variante | val a 100M |", "|---|---|"]
    for nombre, args in VARIANTES.items():
        tag = f"c100-{nombre}"
        subprocess.run(["uv", "run", "slm-train", piloto.CONFIG, "--mode", "ternary", "--tag", tag,
                        "--stop-after", "6101", "--set", *piloto.LARGO, *C2, f"train.lr={LR}",
                        f"train.optim_args={args}", "train.seed=0"])
        previas = piloto.carpetas(f"p25m-ternary-s0-{tag}")
        ultimo = json.loads((previas[-1] / "metrics.jsonl").read_text().splitlines()[-1]) if previas else {}
        val = f"{ultimo['val_loss']:.3f}" if ultimo.get("step") == 6100 else "falló"
        lineas.append(f"| {nombre} | {val} |")
        (piloto.RUNS / "c100.md").write_text("\n".join(lineas) + "\n")
    print("c100 terminado")


if __name__ == "__main__":
    main()
