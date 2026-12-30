"""Gradient checkpointing por bloque: solo se guarda la entrada de cada uno y el resto se recalcula.

Envuelve el forward de cada bloque de `model.blocks`, sin tocar la clase del modelo ni sus
pesos, así que vale para cualquier variante. Sin gradientes (validación) no hace nada.
"""
import torch
from torch.utils.checkpoint import checkpoint


def _envolver(forward):
    def con_checkpoint(*args):
        if not torch.is_grad_enabled():
            return forward(*args)
        return checkpoint(forward, *args, use_reentrant=False)
    return con_checkpoint


def activar_checkpoint(model) -> None:
    for block in model.blocks:
        block.forward = _envolver(block.forward)
