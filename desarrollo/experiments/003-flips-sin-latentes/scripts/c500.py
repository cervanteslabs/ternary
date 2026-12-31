"""C2 y B con escala aprendida, a 500M tokens. Se compara con B (3,448) y C (3,681) del piloto.

Uso: scripts/lanzar.sh 003-c500 uv run python experiments/003-flips-sin-latentes/scripts/c500.py
Deja la tabla en runs/003-flips-sin-latentes/c500.md.
"""
import piloto
from c2 import C2, LR

ESCALA = [f"model.kind={piloto.E}/piezas/modelo.py:EscalaLM"]


def resumen() -> None:
    lineas = ["# C2 y B con escala aprendida, 500M tokens", "", "| brazo | loss | segundos |", "|---|---|---|"]
    lineas += [f"| {h['brazo']} | {h['loss']:.4f} | {h.get('segundos')} |" for h in piloto.hechos]
    (piloto.RUNS / "c500.md").write_text("\n".join(lineas) + "\n")


def main():
    piloto.resumen = resumen
    piloto.correr("final", "C2", 3e-3, "fin-C2", "ternary",
                  [*piloto.LARGO, *C2, f"train.lr={LR}", "train.optim_args={flip_frac: 0.003}"])
    piloto.correr("final", "B-escala", LR, "fin-Besc", "ternary", [*piloto.LARGO, *ESCALA, f"train.lr={LR}"])
    print("c500 terminado")


if __name__ == "__main__":
    main()
