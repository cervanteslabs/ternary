"""Un run es autocontenido: pesos, config del modelo y copia del tokenizer.

Los checkpoints antiguos deben cargar siempre: una clave nueva se lee con `ck.get` y un valor
por defecto que reproduzca lo de antes (lo comprueba tests/test_golden.py).
"""
import shutil
from dataclasses import asdict
from pathlib import Path

import torch

from .models import build_model
from .quant import set_lambda, set_quant
from .tokenizer import Tokenizer


def save_run(run_dir, model, tok: Tokenizer, **extra) -> None:
    run_dir = Path(run_dir)
    shutil.copyfile(tok.path, run_dir / "tokenizer.json")
    torch.save({"model": model.state_dict(), "model_cfg": asdict(model.cfg), **extra}, run_dir / "ckpt.pt")


def load_run(run_dir, device):
    """Devuelve (modelo, tokenizer, checkpoint)."""
    run_dir = Path(run_dir)
    ck = torch.load(run_dir / "ckpt.pt", map_location=device, weights_only=True)
    section = dict(ck["model_cfg"])
    vocab_size = section.pop("vocab_size")
    model, _ = build_model({**section, "kind": ck.get("model_kind", "tinylm")}, vocab_size)
    model.to(device).load_state_dict(ck["model"])
    set_quant(model, ck["quant"])
    set_lambda(model, ck["lam"])
    model.eval()
    return model, Tokenizer(run_dir / "tokenizer.json"), ck
