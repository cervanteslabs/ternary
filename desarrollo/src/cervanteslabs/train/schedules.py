"""Funciones del paso de entrenamiento: cuánto de ternario y qué learning rate."""
import math

from ..config import QuantConfig


def lambda_at(mode: str, frac: float, q: QuantConfig) -> float:
    if mode == "fp":
        return 0.0
    if mode == "ternary":
        return 1.0
    start, end = q.transicion_inicio, q.transicion_fin
    return min(max((frac - start) / (end - start), 0.0), 1.0)


def lr_at(step: int, total: int, warmup: int, peak: float, floor: float = 0.05) -> float:
    if step < warmup:
        return peak * (step + 1) / warmup
    t = (step - warmup) / max(total - warmup, 1)
    return peak * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * t)))
