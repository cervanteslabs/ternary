"""Filas del minigolfo (1001 tokens, una lengua cada una): una fila es un ejemplo, sin cortes.

data_dir es data/009-llave-idioma/<mezcla>: su mezcla.json dice cuántas filas de cada lengua se usan
(las primeras de ../<lengua>.npy). Cada lote se reparte entre las lenguas en la proporción de la mezcla.

Puntuación: BPB por lengua en las 10.000 filas de validación (todas las lenguas, también las que el brazo
no ve), y por tramo de posición en la fila. Los bytes de cada token salen del vocabulario ByteLevel
(un carácter = un byte); los especiales cuentan 0.
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cervanteslabs.precision import autocast

TRAMOS = ((0, 64), (64, 256), (256, 1000))
N_VAL_LOG = 4       # filas por lengua en el val rápido del entrenamiento
N_MONITOR = 8       # filas por lote del monitor de gradientes


def bytes_por_token(tok) -> np.ndarray:
    vocab = tok._tok.get_vocab(with_added_tokens=False)
    especiales = {t.content for t in tok._tok.get_added_tokens_decoder().values()}
    n = np.zeros(tok.vocab_size, dtype=np.int64)
    for t, i in vocab.items():
        n[i] = 0 if t in especiales else len(t)
    return n


class Task:
    def __init__(self, data_dir, tok, max_len: int):
        self.dir, self.tok = Path(data_dir), tok
        raiz = self.dir.parent
        self.mezcla = json.loads((self.dir / "mezcla.json").read_text())
        self.filas = {L: np.load(raiz / f"{L}.npy", mmap_mode="r")[:n] for L, n in self.mezcla.items()}
        self.val_filas = np.load(raiz / "val.npy", mmap_mode="r")
        self.val_lang = np.load(raiz / "val_lang.npy")
        ancho = self.val_filas.shape[1] - 1
        if max_len != ancho:
            raise ValueError(f"model.max_len tiene que ser {ancho} (filas de {ancho + 1} tokens)")
        self.bytes = bytes_por_token(tok)
        self.device = "cpu"

    def _tensor(self, filas):
        x = torch.from_numpy(np.asarray(filas, dtype=np.int64)).to(self.device)
        return x[:, :-1], x[:, 1:]

    def _val_de(self, L, desde, n):
        return self.val_filas[np.flatnonzero(self.val_lang == L)[desde:desde + n]]

    def prepare(self, device: str) -> None:
        self.device = device

    def describe(self) -> str:
        return " + ".join(f"{L} {n // 1000}k filas" for L, n in self.mezcla.items())

    def reparto(self, batch_size: int) -> dict:
        total = sum(self.mezcla.values())
        k = {L: batch_size * n / total for L, n in self.mezcla.items()}
        if any(v != int(v) for v in k.values()):
            raise ValueError(f"lote {batch_size} no se reparte exacto en la mezcla {self.mezcla}")
        return {L: int(v) for L, v in k.items()}

    def sample_batch(self, generator: torch.Generator, batch_size: int):
        """Con reemplazo dentro de cada lengua: reanudar desde state.pt da el mismo resultado."""
        partes = []
        for L, k in self.reparto(batch_size).items():
            idx = torch.randint(len(self.filas[L]), (k,), generator=generator).sort().values
            partes.append(self.filas[L][idx.numpy()])
        return self._tensor(np.concatenate(partes))

    def val_batch(self):
        return self._tensor(np.concatenate([self._val_de(L, 0, N_VAL_LOG) for L in self.mezcla]))

    def lotes_monitor(self) -> dict:
        """Dos lotes disjuntos de validación por lengua de la mezcla: {L: [(x, y), (x, y)]}."""
        return {L: [self._tensor(self._val_de(L, N_VAL_LOG + i * N_MONITOR, N_MONITOR)) for i in range(2)]
                for L in self.mezcla}

    @torch.no_grad()
    def evaluate(self, model, run_dir, precision: str = "fp32", suffix: str = "") -> dict:
        self.device = next(model.parameters()).device.type
        bytes_tok = torch.from_numpy(self.bytes).to(self.device)
        res = {}
        for L in sorted(set(self.val_lang.tolist())):
            filas = self.val_filas[np.flatnonzero(self.val_lang == L)]
            nats = torch.zeros(len(TRAMOS), dtype=torch.float64)
            nbytes = torch.zeros(len(TRAMOS), dtype=torch.float64)
            ntok = 0
            for i in range(0, len(filas), 16):
                x, y = self._tensor(filas[i:i + 16])
                with autocast(self.device, precision):
                    logits = model(x)
                ce = F.cross_entropy(logits.float().transpose(1, 2), y, reduction="none")
                b = bytes_tok[y]
                for j, (a, z) in enumerate(TRAMOS):
                    nats[j] += ce[:, a:z].sum().item()
                    nbytes[j] += b[:, a:z].sum().item()
                ntok += y.numel()
            bpb = lambda n, b: round(float(n / b / math.log(2)), 5)
            res[L] = {"bpb": bpb(nats.sum(), nbytes.sum()), "loss": round(float(nats.sum()) / ntok, 5),
                      "tokens": ntok, "bytes": int(nbytes.sum()),
                      "bpb_tramos": {f"{a}-{z - 1}": bpb(n, b) for (a, z), n, b in zip(TRAMOS, nats, nbytes)}}
        print(res)
        return res
