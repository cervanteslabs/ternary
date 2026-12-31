"""Texto en streaming: ventanas aleatorias de train.bin; la puntuación es la pérdida en val.bin."""
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cervanteslabs.precision import autocast

VENTANAS_LOG = 32  # val rápido durante el entrenamiento


class Task:
    def __init__(self, data_dir, tok, max_len: int):
        self.data_dir, self.tok, self.max_len = Path(data_dir), tok, max_len

    def _load(self, name):
        return np.memmap(self.data_dir / f"{name}.bin", dtype=np.uint16, mode="r")

    def _windows(self, data, starts):
        x = np.stack([data[s:s + self.max_len + 1] for s in starts]).astype(np.int64)
        x = torch.from_numpy(x).to(self.device)
        return x[:, :-1], x[:, 1:]

    def prepare(self, device: str) -> None:
        self.device = device
        self.train, val = self._load("train"), self._load("val")
        step = self.max_len + 1
        self.val = self._windows(val, range(0, VENTANAS_LOG * step * 8, step * 8))

    def describe(self) -> str:
        return f"train={len(self.train) / 1e6:.1f}M tokens"

    def sample_batch(self, generator: torch.Generator, batch_size: int):
        starts = torch.randint(len(self.train) - self.max_len - 1, (batch_size,), generator=generator)
        return self._windows(self.train, starts.tolist())

    def val_batch(self):
        return self.val

    @torch.no_grad()
    def evaluate(self, model, run_dir, precision: str = "fp32", suffix: str = "") -> dict:
        self.device = next(model.parameters()).device.type
        val, step = self._load("val"), self.max_len + 1
        starts = list(range(0, len(val) - step, step))
        total, n = 0.0, 0
        for i in range(0, len(starts), 16):
            x, y = self._windows(val, starts[i:i + 16])
            with autocast(self.device, precision):
                logits = model(x)
            total += F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="sum").item()
            n += y.numel()
        result = {"val": {"loss": total / n, "tokens": n}}
        print(result)
        return result
