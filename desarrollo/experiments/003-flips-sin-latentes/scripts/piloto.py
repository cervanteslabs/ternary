"""El piloto de una noche: barridos cortos de 50M tokens y finales A/B/C de 500M, una semilla.

Uso: scripts/lanzar.sh 003-piloto uv run python experiments/003-flips-sin-latentes/scripts/piloto.py
Se puede relanzar: los runs terminados se saltan y los cortados se reanudan.
Deja la tabla en runs/003-flips-sin-latentes/resumen.md (se actualiza tras cada run).
"""
import json
import subprocess
import time
from pathlib import Path

E = "experiments/003-flips-sin-latentes"
CONFIG = f"{E}/configs/25m.yaml"
RUNS = Path("runs/003-flips-sin-latentes")
FLIP = [f"model.kind={E}/piezas/modelo.py:FlipLM", f"train.optimizer={E}/piezas/optim.py:flip"]
CORTO = ["train.steps=3052", "train.warmup=150", "eval.precision=bf16"]  # 50M tokens
LARGO = ["train.steps=30518"]  # 500M tokens
hechos: list[dict] = []


def carpetas(nombre: str) -> list[Path]:
    """nombre, nombre-2, nombre-3... en orden."""
    todas = [RUNS / nombre] + [RUNS / f"{nombre}-{n}" for n in range(2, 10)]
    return [c for c in todas if c.exists()]


def correr(fase: str, brazo: str, valor, tag: str, mode: str, sets: list[str], seed: int = 0) -> float:
    nombre = f"p25m-{mode}-s{seed}-{tag}"
    for intento in range(3):
        previas = carpetas(nombre)
        if previas and (previas[-1] / "eval.json").exists():
            break
        if previas and (previas[-1] / "state.pt").exists():
            cmd = ["uv", "run", "slm-train", "--resume", str(previas[-1])]
        else:
            cmd = ["uv", "run", "slm-train", CONFIG, "--mode", mode, "--tag", tag,
                   "--set", *sets, f"train.seed={seed}"]
        print(f"\n=== {nombre} (intento {intento + 1})", flush=True)
        if subprocess.run(cmd).returncode == 0:
            break
        time.sleep(600)  # suele ser la GPU ocupada por otra cosa
    previas = carpetas(nombre)
    if not previas or not (previas[-1] / "eval.json").exists():
        hechos.append({"fase": fase, "brazo": brazo, "valor": valor, "seed": seed, "loss": float("inf")})
        resumen()
        return float("inf")
    ev = json.loads((previas[-1] / "eval.json").read_text())
    ultimo = json.loads((previas[-1] / "metrics.jsonl").read_text().splitlines()[-1])
    hechos.append({"fase": fase, "brazo": brazo, "valor": valor, "seed": seed, "loss": ev["splits"]["val"]["loss"],
                   "segundos": ev.get("train_seconds"), "cero": ultimo.get("cero"),
                   "nunca": ultimo.get("ceros_nunca_movidos"), "flips": ultimo.get("flips_por_paso")})
    resumen()
    return hechos[-1]["loss"]


def resumen() -> None:
    cab = ["fase", "brazo", "valor", "seed", "loss", "segundos", "cero", "nunca", "flips"]
    lineas = ["# Piloto 003 (25M)", "", "| " + " | ".join(cab) + " |", "|---" * len(cab) + "|"]
    lineas += ["| " + " | ".join(str(round(v, 4) if isinstance(v, float) and k != "flips" else v)
                                 for k, v in ((k, h.get(k)) for k in cab)) + " |" for h in hechos]
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / "resumen.md").write_text("\n".join(lineas) + "\n")


def mejor(brazo: str, valores, hacer) -> float:
    perdidas = {v: hacer(v) for v in valores}
    elegido = min(perdidas, key=perdidas.get)
    print(f"*** {brazo}: mejor valor {elegido} ({perdidas[elegido]:.4f})", flush=True)
    return elegido


def main():
    lr_b = mejor("B", [5e-4, 1e-3, 2e-3, 4e-3], lambda lr: correr(
        "barrido", "B", lr, f"bar-B-{lr}", "ternary", [*CORTO, f"train.lr={lr}"]))
    frac = mejor("C", [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2], lambda f: correr(
        "barrido", "C", f, f"bar-C-{f}", "ternary",
        [*CORTO, *FLIP, f"train.lr={lr_b}", f"train.optim_args={{flip_frac: {f}}}"]))
    lr_a = mejor("A", [5e-4, 1e-3, 2e-3], lambda lr: correr(
        "barrido", "A", lr, f"bar-A-{lr}", "fp", [*CORTO, f"train.lr={lr}"]))

    brazos = {
        "A": ("fp", [f"train.lr={lr_a}"], lr_a),
        "B": ("ternary", [f"train.lr={lr_b}"], lr_b),
        "C": ("ternary", [*FLIP, f"train.lr={lr_b}", f"train.optim_args={{flip_frac: {frac}}}"], frac),
    }
    for letra in "BCA":  # B y C primero: son la comparación que importa
        mode, sets, valor = brazos[letra]
        correr("final", letra, valor, f"fin-{letra}", mode, [*LARGO, *sets])
    print("piloto terminado")


if __name__ == "__main__":
    main()
