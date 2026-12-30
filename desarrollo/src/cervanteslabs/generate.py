"""Generación greedy por lotes.

Sin KV cache: cada token nuevo recalcula la frase. Con frases de ~50 tokens sale
barato; con contextos largos habrá que añadirla.
"""
import torch

from .precision import autocast
from .tokenizer import Tokenizer


@torch.inference_mode()
def generate(model, tok: Tokenizer, texts: list[str], max_new: int = 64, batch_size: int = 256,
             precision: str = "fp32") -> list[str]:
    model.eval()
    device = next(model.parameters()).device
    prompts = [p[: model.cfg.max_len - 1] for p in tok.prompts(texts)]
    out: list[str] = []
    for start in range(0, len(prompts), batch_size):
        batch = prompts[start : start + batch_size]
        longest = max(map(len, batch))
        width = min(longest + max_new, model.cfg.max_len)
        ids = torch.full((len(batch), width), tok.pad, dtype=torch.long)
        for i, p in enumerate(batch):
            ids[i, : len(p)] = torch.tensor(p)
        ids = ids.to(device)
        start_pos = torch.tensor([len(p) for p in batch], device=device)
        pos = start_pos.clone()  # siguiente hueco libre de cada fila
        done = torch.zeros(len(batch), dtype=torch.bool, device=device)
        rows = torch.arange(len(batch), device=device)

        for step in range(width - longest):
            # Padding a la derecha + atención causal: el relleno no afecta a lo anterior.
            with autocast(device.type, precision):
                logits = model(ids[:, : longest + step])
            nxt = logits[rows, pos - 1].argmax(-1)
            done |= nxt == tok.eos
            if done.all():
                break
            ids[rows, pos] = torch.where(done, tok.pad, nxt)
            pos += (~done).long()

        out += [tok.decode(row[a:b]) for row, a, b in
                zip(ids.tolist(), start_pos.tolist(), pos.tolist())]
    return out
