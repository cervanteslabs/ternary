"""AdamW igual que el de la librería, más el coseno entre los gradientes de cada lengua en metrics.jsonl.

En cada registro (log_every), con lotes fijos de validación (task.lotes_monitor: dos por lengua):
  - cos_L_L: entre los dos lotes de la misma lengua. Es la referencia: el ruido de lote solo ya lo baja de 1.
  - cos_A_B: entre el primer lote de A y el de B (y entre los segundos), media de los dos.
  - opuestos_A_B y azar_A_B: fracción de pesos con signo opuesto, y la que darían dos gradientes al azar
    con ese coseno (½ − arcsin(cos)/π).
  - *_bloques: lo mismo por bloque del transformer (coseno de los pesos del bloque juntos).
Solo los pesos ternarios (BitLinear), no el embedding. Con autograd.grad: no toca los .grad del entrenamiento.
"""
import math
from itertools import combinations
from pathlib import Path

import torch
import torch.nn.functional as F

from cervanteslabs.precision import autocast
from cervanteslabs.quant import BitLinear
from cervanteslabs.registry import load_file
from cervanteslabs.tokenizer import Tokenizer
from cervanteslabs.train.optimizers import adamw

E = Path(__file__).resolve().parents[1]


def _bloque(nombre: str) -> int:
    return int(nombre.split(".")[1])


def comparar(ga: list, gb: list, bloques: list) -> dict:
    """Coseno global y por bloque, y fracción de signos opuestos, entre dos listas de gradientes."""
    nb = max(bloques) + 1
    dot, na, nb2 = [0.0] * nb, [0.0] * nb, [0.0] * nb
    opuestos, n = 0.0, 0
    for a, b, k in zip(ga, gb, bloques):
        dot[k] += (a * b).sum().item()
        na[k] += (a * a).sum().item()
        nb2[k] += (b * b).sum().item()
        ambos = (a != 0) & (b != 0)
        opuestos += ((a.sign() != b.sign()) & ambos).sum().item()
        n += ambos.sum().item()
    cos = sum(dot) / math.sqrt(sum(na) * sum(nb2))
    return {"cos": cos, "bloques": [d / math.sqrt(x * y) for d, x, y in zip(dot, na, nb2)],
            "opuestos": opuestos / max(n, 1)}


def adamw_lenguas(model, cfg, device):
    opt = adamw(model, cfg, device)
    nombres, capas = zip(*[(n, m) for n, m in model.named_modules() if isinstance(m, BitLinear)])
    bloques = [_bloque(n) for n in nombres]
    pesos = [m.weight for m in capas]
    task = load_file(E / "task.py").Task(cfg.data_dir, Tokenizer(cfg.tokenizer), cfg.model["max_len"])
    task.prepare(device)
    lotes = task.lotes_monitor()

    def gradiente(x, y):
        with autocast(device, cfg.train.precision):
            logits = model.forward(x)  # sin compilar
        loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten())
        return [g.float() for g in torch.autograd.grad(loss, pesos)]

    def stats():
        g = {L: [gradiente(*b) for b in par] for L, par in lotes.items()}
        out = {}
        for L in g:
            r = comparar(g[L][0], g[L][1], bloques)
            out[f"cos_{L}_{L}"] = round(r["cos"], 4)
            out[f"cos_{L}_{L}_bloques"] = [round(c, 4) for c in r["bloques"]]
        for A, B in combinations(g, 2):
            r = [comparar(g[A][i], g[B][i], bloques) for i in range(2)]
            cos = (r[0]["cos"] + r[1]["cos"]) / 2
            out[f"cos_{A}_{B}"] = round(cos, 4)
            out[f"cos_{A}_{B}_bloques"] = [round((a + b) / 2, 4) for a, b in zip(r[0]["bloques"], r[1]["bloques"])]
            out[f"opuestos_{A}_{B}"] = round((r[0]["opuestos"] + r[1]["opuestos"]) / 2, 4)
            out[f"azar_{A}_{B}"] = round(0.5 - math.asin(cos) / math.pi, 4)
        return out

    opt.stats = stats
    return opt
