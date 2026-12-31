"""Todas las fases de calidad del 007, con los criterios del README.

Uso: scripts/lanzar.sh 007-tanda uv run python experiments/007-ternario-fp4/scripts/tanda.py [--humo]
Se puede relanzar: los runs terminados se saltan y los cortados se reanudan.
Deja la tabla en runs/007-ternario-fp4/resumen.md (se actualiza tras cada run).
--humo: 20 pasos por run y todas las fases, para probar la tanda (resumen-humo.md).
"""
import json
import subprocess
import sys
import time
from pathlib import Path

CONFIG = "experiments/007-ternario-fp4/configs/base.yaml"
RUNS = Path("runs/007-ternario-fp4")
NOMBRE, TABLA = "p25m", "resumen"
HUMO = "--humo" in sys.argv
CORTO = ["train.steps=20", "train.warmup=5", "train.save_every=10"] if HUMO else []
LARGO = CORTO or ["train.steps=30518", "train.warmup=500"]
# brazo: (mode, fp4, lr del filtro, lr a barrer además)
BRAZOS = {"a4": ("fp", "few", 0.001, (0.0005, 0.002)),
          "b-f": ("ternary", "f", 0.002, ()),
          "b-fe": ("ternary", "fe", 0.002, ()),
          "b4": ("ternary", "few", 0.002, (0.0005, 0.001, 0.004))}
SEMILLAS = (0, 1)
MARGEN_50M, MARGEN_500M, CERCA = 0.08, 0.05, 0.02
B_50M = [Path(f"runs/005-backward-disperso/p25m-ternary-s{s}-n02") for s in (0, 1, 2)]
B_500M = Path("runs/003-flips-sin-latentes/p25m-ternary-s0-fin-B")
A_500M = Path("runs/003-flips-sin-latentes/p25m-fp-s0-fin-A")
filas, notas = [], []


def media(valores):
    return sum(valores) / len(valores)


def resumen():
    lineas = ["# 007", "", "| run | brazo | tokens | lr | semilla | val loss | segundos |", "|---" * 7 + "|"]
    lineas += ["| " + " | ".join(f) + " |" for f in filas]
    RUNS.mkdir(parents=True, exist_ok=True)
    (RUNS / f"{TABLA}{'-humo' if HUMO else ''}.md").write_text("\n".join(lineas + ["", *notas]) + "\n")


def nota(texto):
    print(f"*** {texto}", flush=True)
    notas.append(f"- {texto}")
    resumen()


def loss(run, fichero="eval.json"):
    return json.loads((run / fichero).read_text())["splits"]["val"]["loss"]


def correr(brazo, mode, sets, lr, seed, tag, tokens="50M"):
    nombre = f"{NOMBRE}-{mode}-s{seed}-{tag}{'-humo' if HUMO else ''}"
    for intento in range(3):
        previas = [c for c in [RUNS / nombre, *(RUNS / f"{nombre}-{i}" for i in range(2, 10))] if c.exists()]
        if previas and (previas[-1] / "eval.json").exists():
            break
        if previas and (previas[-1] / "state.pt").exists():
            cmd = ["uv", "run", "slm-train", "--resume", str(previas[-1])]
        else:
            cmd = ["uv", "run", "slm-train", CONFIG, "--mode", mode, "--tag", tag + ("-humo" if HUMO else ""),
                   "--set", *sets, f"train.lr={lr}", f"train.seed={seed}"]
        print(f"\n=== {nombre} (intento {intento + 1})", flush=True)
        if subprocess.run(cmd).returncode == 0:
            previas = [c for c in [RUNS / nombre, *(RUNS / f"{nombre}-{i}" for i in range(2, 10))] if c.exists()]
            break
        time.sleep(5 if HUMO else 600)  # suele ser la GPU ocupada por otra cosa
    if not previas or not (previas[-1] / "eval.json").exists():
        nota(f"FALLÓ {nombre}: ver el log")
        return float("inf")
    ev = json.loads((previas[-1] / "eval.json").read_text())
    valor = ev["splits"]["val"]["loss"]
    filas.append([previas[-1].name, brazo, tokens, str(lr), str(seed), f"{valor:.4f}", str(ev.get("train_seconds"))])
    resumen()
    return valor


def reevaluar_bf16(run):
    """Los runs de 500M del 003 se evaluaron en FP32: añade eval-bf16.json sin tocar eval.json."""
    if not (run / "eval-bf16.json").exists():
        subprocess.run(["uv", "run", "slm-eval", str(run), "--precision", "bf16"], check=True)
    return loss(run, "eval-bf16.json")


def main():
    b = media([loss(r) for r in B_50M])
    nota(f"B a 50M (005, 3 semillas): {b:.4f}")

    # Fase 1: filtro. Una semilla entera antes de la siguiente.
    filtro = {}
    for seed in SEMILLAS:
        for brazo, (mode, fp4, lr, _) in BRAZOS.items():
            valor = correr(brazo, mode, [f"model.fp4={fp4}", *CORTO], lr, seed, brazo)
            filtro.setdefault(brazo, []).append(valor)
    for brazo, valores in filtro.items():
        nota(f"filtro {brazo}: {media(valores):.4f} ({media(valores) - b:+.4f} frente a B)")

    # Fase 2: lr (semilla 0). El lr del filtro ya está corrido.
    mejor = {}
    for brazo, (mode, fp4, lr0, otros) in BRAZOS.items():
        if not otros:
            continue
        perdidas = {lr0: filtro[brazo][0]}
        for lr in otros:
            perdidas[lr] = correr(brazo, mode, [f"model.fp4={fp4}", *CORTO], lr, 0, f"{brazo}-lr{lr}")
        mejor[brazo] = min(perdidas, key=perdidas.get)
        nota(f"mejor lr de {brazo}: {mejor[brazo]} ({perdidas[mejor[brazo]]:.4f})")
        if brazo == "b4":  # el criterio se mira con dos semillas también si cambia el lr
            if mejor[brazo] == lr0:
                b4 = media(filtro[brazo])
            else:
                otra = correr(brazo, mode, [f"model.fp4={fp4}", *CORTO], mejor[brazo], 1, f"b4-lr{mejor[brazo]}")
                b4 = media([perdidas[mejor[brazo]], otra])

    pasa = b4 - b <= MARGEN_50M
    nota(f"fase 1: B4 - B = {b4 - b:+.4f} (límite {MARGEN_50M}): {'PASA' if pasa else 'NO PASA'}")
    if not pasa and not HUMO:
        nota("tanda terminada sin 500M")
        return

    # Fase 3: 500M tokens.
    finales = {}
    for brazo in ("b4", "a4"):
        mode, fp4 = BRAZOS[brazo][:2]
        finales[brazo] = correr(brazo, mode, [f"model.fp4={fp4}", *LARGO], mejor[brazo], 0, f"{brazo}-500", "500M")
    b500, a500 = reevaluar_bf16(B_500M), reevaluar_bf16(A_500M)
    nota(f"500M en BF16, del 003 y sin compile: A {a500:.4f}, B {b500:.4f}")
    dif = finales["b4"] - b500
    if HUMO or abs(dif - MARGEN_500M) <= CERCA:
        nota("B4 cerca del límite: se repite B a 500M con compile")
        b500 = correr("b", "ternary", list(LARGO), BRAZOS["b4"][2], 0, "b-500", "500M")
        dif = finales["b4"] - b500
    nota(f"fase 3: B4 - B = {dif:+.4f} (límite {MARGEN_500M}): {'PASA' if dif <= MARGEN_500M else 'NO PASA'}")
    nota("tanda terminada")


if __name__ == "__main__":
    main()
