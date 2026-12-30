"""Tarea genérica de pares: {"text": ..., "answer": ...}, una línea JSON por ejemplo.

Una tarea decide de dónde salen los batches y cómo se puntúa; el bucle de entrenamiento no
sabe nada más. Un experimento puede heredar de PairsTask (ver experiments/001-ordenes-json/task.py);
otro tipo de datos (p. ej. texto en streaming) es otra clase con los mismos métodos.
"""
import json
from pathlib import Path

import torch

from ..generate import generate
from ..tokenizer import Tokenizer

IGNORAR = -100  # posiciones que no cuentan en la pérdida


def read_jsonl(path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def build_tensors(path, tok: Tokenizer, max_len: int):
    """Devuelve (inputs, targets, longitudes).

    Solo se aprende la respuesta (lo que sigue a SEP); la orden es contexto.
    """
    rows = read_jsonl(Path(path))
    prompts = tok.prompts([r["text"] for r in rows])
    answers = tok.encode_batch([r["answer"] for r in rows])
    seqs = [p + a + [tok.eos] for p, a in zip(prompts, answers)]

    lengths = torch.tensor([len(s) - 1 for s in seqs])
    width = int(lengths.max())
    if width > max_len:
        raise ValueError(f"hay ejemplos de {width} tokens y max_len={max_len} en {path}")
    inputs = torch.full((len(seqs), width), tok.pad, dtype=torch.long)
    targets = torch.full((len(seqs), width), IGNORAR, dtype=torch.long)
    for i, (s, p) in enumerate(zip(seqs, prompts)):
        inputs[i, : len(s) - 1] = torch.tensor(s[:-1])
        targets[i, len(p) - 1 : len(s) - 1] = torch.tensor(s[len(p) :])
    return inputs, targets, lengths


def batch_width(lengths: torch.Tensor, idx: torch.Tensor, max_width: int, multiple: int = 8) -> int:
    """Recorta el relleno del batch. Se redondea a múltiplos de 8 para que haya pocos
    tamaños distintos y PyTorch reutilice la memoria en vez de acumular bloques."""
    longest = int(lengths[idx].max())
    return min(-(-longest // multiple) * multiple, max_width)


class PairsTask:
    def __init__(self, data_dir, tok: Tokenizer, max_len: int):
        self.data_dir, self.tok, self.max_len = Path(data_dir), tok, max_len

    # ---- entrenamiento
    def prepare(self, device: str) -> None:
        """Carga train y val (todo en la GPU: estos corpus son pequeños)."""
        x, y, self.lengths = build_tensors(self.data_dir / "train.jsonl", self.tok, self.max_len)
        vx, vy, _ = build_tensors(self.data_dir / "val.jsonl", self.tok, self.max_len)
        self.x, self.y = x.to(device), y.to(device)
        self.val = vx[:512].to(device), vy[:512].to(device)

    def describe(self) -> str:
        return f"train={len(self.x)} ejemplos"

    def sample_batch(self, generator: torch.Generator, batch_size: int):
        # El generador vive en CPU: no hay que sincronizar la GPU y su estado se puede guardar.
        idx = torch.randint(len(self.x), (batch_size,), generator=generator)
        width = batch_width(self.lengths, idx, self.x.size(1))
        gidx = idx.to(self.x.device, non_blocking=True)
        return self.x[gidx, :width], self.y[gidx, :width]

    def val_batch(self):
        return self.val

    # ---- evaluación
    def is_correct(self, pred: str, gold: str) -> bool:
        return pred == gold

    def score(self, preds: list[str], golds: list[str]) -> dict:
        n = len(golds)
        return {"exacto": sum(map(self.is_correct, preds, golds)) / n, "n": n}

    def evaluate(self, model, run_dir: Path, precision: str = "fp32", suffix: str = "") -> dict:
        """Puntúa cada test_*.jsonl y deja ejemplos fallados en errores_*.jsonl."""
        splits = {}
        for path in sorted(self.data_dir.glob("test_*.jsonl")):
            rows = read_jsonl(path)
            preds = generate(model, self.tok, [r["text"] for r in rows], precision=precision)
            splits[path.stem] = self.score(preds, [r["answer"] for r in rows])
            errors = [{**r, "pred": p} for r, p in zip(rows, preds) if not self.is_correct(p, r["answer"])]
            (run_dir / f"errores_{path.stem}{suffix}.jsonl").write_text(
                "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in errors[:100]), encoding="utf-8")
            print(path.stem, splits[path.stem])
        return splits
