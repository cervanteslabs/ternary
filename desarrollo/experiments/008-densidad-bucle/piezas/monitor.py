"""AdamW igual que el de la librería, más medidas del conflicto entre pasadas en metrics.jsonl.

En cada registro (log_every):
  - cambio_neto, neg/cero/pos...: los de FlipStats del 003 (trits que cambian desde el registro anterior).
  - cerca_umbral: fracción de latentes con | |w|/escala − umbral | < 0,05.
  - cos_pasadas, opuestos_pasadas: en un lote fijo, coseno entre el gradiente de cada matriz en la pasada 1
    y en la 2, y fracción de pesos con signo opuesto. Media ponderada por tamaño; solo con bucle.
El gradiente por pasada se reconstruye como grad_salida ⊗ entrada de cada llamada a la capa
(con la entrada antes de cuantizarla a int8: aproximado en ternario, exacto en fp).
Se calcula con autograd.grad: no toca los .grad del entrenamiento, que sigue siendo idéntico.
"""
from pathlib import Path

import torch
import torch.nn.functional as F

from cervanteslabs.quant import BitLinear
from cervanteslabs.registry import load_file
from cervanteslabs.tokenizer import Tokenizer

E = Path(__file__).resolve().parents[1]
adamw_stats = load_file(E.parent / "003-flips-sin-latentes/piezas/optim.py").adamw_stats
N_LOTE = 128


def gradientes_por_pasada(model, ids, targets):
    """{capa: [G_pasada1, G_pasada2, ...]}, cada G con la forma del peso."""
    capas = [m for m in model.modules() if isinstance(m, BitLinear)]
    entradas, grads, hooks = {m: [] for m in capas}, {m: [] for m in capas}, []

    def fwd(m, inp, out):
        k = len(entradas[m])
        entradas[m].append(inp[0].detach().float().flatten(0, -2))
        out.register_hook(lambda g: grads[m].append((k, g.detach().float().flatten(0, -2))))

    hooks = [m.register_forward_hook(fwd) for m in capas]
    try:
        logits = model.forward(ids)  # forward sin compilar, para que salten los hooks
        loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=-100)
        torch.autograd.grad(loss, [m.weight for m in capas])
    finally:
        for h in hooks:
            h.remove()
    return {m: [g.T @ entradas[m][k] for k, g in sorted(grads[m], key=lambda kg: kg[0])] for m in capas}


def conflicto(por_pasada) -> dict:
    cos, opuestos, n = 0.0, 0.0, 0
    for gs in por_pasada.values():
        if len(gs) < 2:
            continue
        a, b = gs[0].flatten(), gs[1].flatten()
        cos += F.cosine_similarity(a, b, dim=0).item() * a.numel()
        ambos = (a != 0) & (b != 0)
        opuestos += ((a.sign() != b.sign()) & ambos).sum().item() / max(ambos.sum().item(), 1) * a.numel()
        n += a.numel()
    return {"cos_pasadas": round(cos / n, 4), "opuestos_pasadas": round(opuestos / n, 4)} if n else {}


def adamw_monitor(model, cfg, device):
    opt = adamw_stats(model, cfg, device)
    capas = [m for m in model.modules() if isinstance(m, BitLinear)]
    task = load_file(E / "task.py").Task(cfg.data_dir, Tokenizer(cfg.tokenizer), cfg.model["max_len"])
    task.prepare(device)
    ids, targets = (t[:N_LOTE] for t in task.val_batch())
    base = opt.stats

    def stats():
        out = base()
        with torch.no_grad():
            cerca = sum(int(((m.weight.abs() / m.weight.abs().mean() - m.umbral).abs() < 0.05).sum())
                        for m in capas)
        out["cerca_umbral"] = round(cerca / sum(m.weight.numel() for m in capas), 4)
        out.update(conflicto(gradientes_por_pasada(model, ids, targets)))
        return out

    opt.stats = stats
    return opt
