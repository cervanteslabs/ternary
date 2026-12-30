"""Fábricas de optimizador: f(model, cfg, device, **train.optim_args).

El objeto devuelto necesita `param_groups`, `step`, `zero_grad`, `state_dict` y `load_state_dict`.
El bucle pone el lr del schedule en todos los grupos y apaga el weight decay del primero.
Si tiene `stats()`, lo que devuelva se añade a metrics.jsonl.
"""
import torch

from ..config import Config


def adamw(model, cfg: Config, device: str):
    tc = cfg.train
    decay = [p for p in model.parameters() if p.dim() >= 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": tc.weight_decay}, {"params": other, "weight_decay": 0.0}],
        lr=tc.lr, betas=tuple(tc.betas), fused=device == "cuda",
    )


OPTIMIZERS = {"adamw": adamw}
