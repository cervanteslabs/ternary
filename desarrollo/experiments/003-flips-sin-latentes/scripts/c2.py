"""C2 (segundo momento factorizado) frente a C, en ejecuciones cortas de 50M tokens.

Uso: scripts/lanzar.sh 003-c2 uv run python experiments/003-flips-sin-latentes/scripts/c2.py
Reutiliza `correr` del piloto. Deja la tabla en runs/003-flips-sin-latentes/c2.md.
"""
import piloto

LR = 2e-3
C2 = [f"model.kind={piloto.E}/piezas/modelo.py:FlipLM",
      f"train.optimizer={piloto.E}/piezas/optim.py:flip_factorizado"]


def resumen() -> None:
    lineas = ["# C2 a 50M tokens", "", "| brazo | flip_frac | seed | loss | segundos |", "|---|---|---|---|---|"]
    lineas += [f"| {h['brazo']} | {h['valor']} | {h['seed']} | {h['loss']:.4f} | {h.get('segundos')} |"
               for h in piloto.hechos]
    (piloto.RUNS / "c2.md").write_text("\n".join(lineas) + "\n")


def correr(brazo: str, sets: list[str], frac: float, seed: int, tag: str) -> float:
    return piloto.correr("corto", brazo, frac, tag, "ternary",
                         [*piloto.CORTO, *sets, f"train.lr={LR}", f"train.optim_args={{flip_frac: {frac}}}"], seed)


def main():
    piloto.resumen = resumen  # no pisar la tabla del piloto
    frac = piloto.mejor("C2", [1e-3, 3e-3, 1e-2], lambda f: correr("C2", C2, f, 0, f"bar-C2-{f}"))
    correr("C", piloto.FLIP, 3e-3, 1, "s1-C")  # la semilla 0 de C es el barrido del piloto (4,2566)
    correr("C2", C2, frac, 1, "s1-C2")
    print("c2 terminado")


if __name__ == "__main__":
    main()
