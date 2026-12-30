"""Precisión de la aritmética. Los pesos guardados son siempre FP32.

bf16: autocast hace los productos de matrices en BF16 y deja en FP32 las normas (solo en GPU).
fp32: todo en FP32.
"""
import contextlib

import torch


def autocast(device: str, precision: str):
    if precision == "fp32":
        return contextlib.nullcontext()
    if precision == "bf16":
        return torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda")
    raise ValueError(f"precisión desconocida: {precision}")
