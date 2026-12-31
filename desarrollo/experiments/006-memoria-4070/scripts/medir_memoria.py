"""Pico de memoria y tok/s de un paso STE + AdamW según tamaño, lote, compile y checkpoint.

Uso, con la GPU libre: scripts/lanzar.sh 006-memoria uv run python experiments/006-memoria-4070/scripts/medir_memoria.py
--fp mide el gemelo en coma flotante (solo con compile, sin 1B, y añade 100M).
Cada caso va en un proceso aparte. Datos aleatorios: mide memoria y velocidad, no calidad.
"""
import argparse
import itertools
import json
import subprocess
import sys
import time

import torch
import torch.nn.functional as F

from cervanteslabs.models import build_model
from cervanteslabs.precision import autocast
from cervanteslabs.quant import set_lambda
from cervanteslabs.train.checkpointing import activar_checkpoint

# nombre: (d_model, capas, cabezas); d_ff = 4 * d_model
TAMANOS = {"25M": (512, 8, 8), "100M": (896, 10, 8), "126M": (1024, 10, 8), "300M": (1280, 15, 10), "500M": (1536, 18, 12), "1B": (2048, 20, 16)}
SEQ, VOCAB = 512, 16000


def caso(tam: str, lote: int, compilar: bool, ckpt: bool, device: str, pasos: int = 5, lam: float = 1.0) -> dict:
    d, capas, cabezas = TAMANOS[tam]
    model, _ = build_model(dict(d_model=d, n_layers=capas, n_heads=cabezas, d_ff=4 * d, max_len=SEQ), VOCAB)
    model.to(device)
    set_lambda(model, lam)
    if ckpt:
        activar_checkpoint(model)
    if compilar:
        model.compile()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=device == "cuda")

    def paso():
        ids = torch.randint(0, VOCAB, (lote, SEQ + 1), device=device)
        with autocast(device, "bf16"):
            logits = model(ids[:, :-1])
        F.cross_entropy(logits.float().flatten(0, 1), ids[:, 1:].flatten()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)

    for _ in range(2):  # calentamiento; incluye la compilación
        paso()
    cuda = device == "cuda"
    if cuda:
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(pasos):
        paso()
    if cuda:
        torch.cuda.synchronize()
    out = {"tok_s": round(lote * SEQ * pasos / (time.perf_counter() - t0))}
    if cuda:  # el pico incluye el calentamiento
        out["pico_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
        out["reservado_GiB"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--caso", help="uso interno: JSON con los argumentos de un caso")
    ap.add_argument("--fp", action="store_true")
    args = ap.parse_args()
    if args.caso:
        print(json.dumps(caso(**json.loads(args.caso))))
        return
    libre, total = torch.cuda.mem_get_info()
    if total - libre > 1.5 * 2**30:
        sys.exit(f"la GPU tiene {(total - libre) / 2**30:.1f} GiB ocupados: no mido")
    print("| tamaño | lote | compile | checkpoint | pico GiB | reservado GiB | tok/s |\n|---|---|---|---|---|---|---|")
    tams = ("25M", "100M", "126M", "300M") if args.fp else ("25M", "126M", "300M", "1B")
    compiles = (True,) if args.fp else (False, True)
    for tam, lote, compilar, ckpt in itertools.product(tams, (32, 8), compiles, (False, True)):
        c = dict(tam=tam, lote=lote, compilar=compilar, ckpt=ckpt, device="cuda", lam=0.0 if args.fp else 1.0)
        r = subprocess.run([sys.executable, __file__, "--caso", json.dumps(c)], capture_output=True, text=True)
        if r.returncode == 0:
            m = json.loads(r.stdout.strip().splitlines()[-1])
            res = f"{m['pico_GiB']} | {m['reservado_GiB']} | {m['tok_s']}"
        else:
            res = ("no cabe" if "out of memory" in r.stderr.lower() else "error") + " | — | —"
            if res.startswith("error"):
                print(r.stderr[-2000:], file=sys.stderr)
        print(f"| {tam} | {lote} | {compilar} | {ckpt} | {res} |", flush=True)


if __name__ == "__main__":
    main()
