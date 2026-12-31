"""Antes de la tanda: ¿cuánto tarda de verdad el backward de una capa con topk_unified?

Uso (con la GPU libre): uv run python experiments/005-backward-disperso/scripts/medir.py
Mide G.T @ x y G @ w en bf16, N = 32 x 512 tokens, incluyendo elegir las k columnas.
"""
import time
from pathlib import Path

import torch

from cervanteslabs.registry import load_file

columnas = load_file(Path(__file__).resolve().parents[1] / "piezas/modelo.py").columnas

N = 32 * 512
CAPAS = (("q/k/v/o", 512, 512), ("up", 512, 2048), ("down", 2048, 512))


def medir(f, device, repeticiones=50):
    sync = torch.cuda.synchronize if device == "cuda" else lambda: None
    for _ in range(3):
        f()
    sync()
    t0 = time.perf_counter()
    for _ in range(repeticiones):
        f()
    sync()
    return (time.perf_counter() - t0) / repeticiones * 1000


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    for nombre, entrada, salida in CAPAS:
        x, g, w = (torch.randn(a, b, device=device, dtype=torch.bfloat16)
                   for a, b in ((N, entrada), (N, salida), (salida, entrada)))
        denso_w, denso_x = medir(lambda: g.T @ x, device), medir(lambda: g @ w, device)
        print(f"{nombre}: denso  pesos {denso_w:.3f} ms  entrada {denso_x:.3f} ms")
        for r in (0.25, 0.10, 0.03):
            k = max(1, round(r * salida))

            def cols():
                return columnas(g, k)

            t_w = medir(lambda: g.index_select(1, cols()).T @ x, device)
            t_x = medir(lambda: (c := cols(), g.index_select(1, c) @ w.index_select(0, c)), device)
            print(f"  r={r:<5} k={k:<4} pesos {t_w:.3f} ms ({denso_w / t_w:.1f}x)  "
                  f"entrada {t_x:.3f} ms ({denso_x / t_x:.1f}x)")


if __name__ == "__main__":
    main()
