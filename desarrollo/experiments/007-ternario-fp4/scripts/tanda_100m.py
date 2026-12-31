"""Fase 5, escalón 1: B y B4 a ~100M. Barrido de lr a 50M tokens y el mejor de cada brazo a 500M.

Uso: scripts/lanzar.sh 007-100m uv run python experiments/007-ternario-fp4/scripts/tanda_100m.py
Se puede relanzar, como tanda.py. Deja la tabla en runs/007-ternario-fp4/resumen-100m.md.
"""
import tanda

tanda.CONFIG = "experiments/007-ternario-fp4/configs/100m.yaml"
tanda.NOMBRE, tanda.TABLA = "p100m", "resumen-100m"
LRS = (0.001, 0.002, 0.0005)
BRAZOS = {"b": "", "b4": "few"}


def sets(fp4):
    return [f"model.fp4={fp4}"] if fp4 else []  # vacío es el valor por defecto


def barrer(brazo, fp4):
    def correr(lr):
        return tanda.correr(brazo, "ternary", sets(fp4), lr, 0, f"{brazo}-lr{lr}")

    perdidas = {lr: correr(lr) for lr in LRS}
    mejor = min(perdidas, key=perdidas.get)
    if mejor in (min(LRS), max(LRS)):  # en el borde: un valor más por ese lado
        otro = mejor / 2 if mejor == min(LRS) else mejor * 2
        perdidas[otro] = correr(otro)
        mejor = min(perdidas, key=perdidas.get)
    tanda.nota(f"mejor lr de {brazo}: {mejor} ({perdidas[mejor]:.4f} a 50M)")
    return mejor


def main():
    mejor = {brazo: barrer(brazo, fp4) for brazo, fp4 in BRAZOS.items()}
    final = {brazo: tanda.correr(brazo, "ternary", [*sets(fp4), *tanda.LARGO], mejor[brazo], 0,
                                 f"{brazo}-500", "500M") for brazo, fp4 in BRAZOS.items()}
    dif = final["b4"] - final["b"]
    veredicto = "PASA" if dif <= tanda.MARGEN_500M else "NO PASA"
    tanda.nota(f"500M: B4 - B = {dif:+.4f} (límite {tanda.MARGEN_500M}): {veredicto}")
    tanda.nota("tanda terminada")


if __name__ == "__main__":
    main()
