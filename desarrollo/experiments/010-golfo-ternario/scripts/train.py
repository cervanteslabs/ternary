"""Entrena un brazo del 010. Adaptado de baseline/train.py de cervanteslabs/parametro-golfo (cdff367, Apache-2.0).

    uv run --group golfo torchrun --nproc_per_node=N experiments/010-golfo-ternario/scripts/train.py --brazo T

Misma receta que el baseline: filas en orden, lote 128 x 1.000, AdamW, warmup 2 %, coseno hasta el 10 %, BF16.
Cambia: el brazo, --lr, validación con las filas a partir de la 500.000 y el registro en runs/.
Repetir el mismo comando continúa desde el último checkpoint.
"""
import argparse
import contextlib
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

E = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(E / "piezas"))
import brazos  # noqa: E402
import datos  # noqa: E402
from cervanteslabs.run import record_provenance  # noqa: E402

BATCH, SEED = 128, 101
LR, BETAS, WEIGHT_DECAY, CLIP, WARMUP, FLOOR = 6e-4, (0.9, 0.95), 0.1, 1.0, 0.02, 0.1
CHECKPOINTS = (0.10, 0.25, 0.50, 0.75, 1.00)


def lr_at(step, total, peak=LR):
    warm = max(int(total * WARMUP), 1)
    if step < warm:
        return peak * (step + 1) / warm
    t = (step - warm) / max(total - warm - 1, 1)
    return peak * (FLOOR + (1 - FLOOR) * 0.5 * (1 + math.cos(math.pi * min(t, 1))))


def build_optimizer(net, lr):
    decay = [p for p in net.parameters() if p.dim() >= 2]
    rest = [p for p in net.parameters() if p.dim() < 2]
    return torch.optim.AdamW([{"params": decay, "weight_decay": WEIGHT_DECAY}, {"params": rest, "weight_decay": 0.0}],
                             lr=lr, betas=BETAS, fused=True)


def nombre(brazo, tokens, lr, semilla, pasos=None):
    base = f"{brazo}-{tokens / 1e6:g}M-lr{lr:g}-s{semilla}"
    return base if pasos is None else f"{base}-p{pasos}"


@torch.no_grad()
def validar(net, rows, textos_bytes, microbatch):
    """Pérdida y BPB (sin ponderar por lengua) en filas que no se entrenan."""
    net.eval()
    nats = 0.0
    for chunk in torch.from_numpy(rows).split(microbatch):
        chunk = chunk.cuda()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = net(chunk[:, :-1])
        nats += F.cross_entropy(logits.float().flatten(0, 1), chunk[:, 1:].flatten(), reduction="sum").item()
    net.train()
    return {"val_loss": round(nats / (len(rows) * datos.CTX), 5),
            "val_bpb": round(nats / math.log(2) / textos_bytes, 5)}


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--brazo", choices=["D", "T", "B"], required=True)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--tokens", type=float, default=500e6, help="calendario completo sobre estos tokens")
    ap.add_argument("--semilla", type=int, default=SEED)
    ap.add_argument("--microbatch", type=int, default=16, help="8 en una GPU de 12 GB")
    ap.add_argument("--pasos", type=int, help="prueba corta con este número de pasos")
    ap.add_argument("--barrido", action="store_true", help="no guardar los pesos de cada checkpoint")
    ap.add_argument("--filas-val", type=int, default=1000)
    ap.add_argument("--no-compile", action="store_true")
    return ap.parse_args(argv)


def main():
    args = parse_args()
    os.chdir(E.parents[1])
    world, local = int(os.environ.get("WORLD_SIZE", 1)), int(os.environ.get("LOCAL_RANK", 0))
    main_rank = local == 0
    out = Path("runs", E.name, nombre(args.brazo, args.tokens, args.lr, args.semilla, args.pasos))
    total = args.pasos or int(args.tokens) // (BATCH * datos.CTX)
    fuentes = [E / "piezas" / "brazos.py", E / "piezas" / "golfo_model.py", Path(__file__),
               E.parents[1] / "src/cervanteslabs/models/tinylm.py", E.parents[1] / "src/cervanteslabs/quant/layers.py",
               E.parents[1] / "src/cervanteslabs/quant/ternary.py"]
    config = {
        "brazo": args.brazo, "lr": args.lr, "semilla": args.semilla, "pasos": args.pasos, "tokens": args.tokens,
        "dataset": datos.DATASET, "revision": datos.REVISION, "modelo": brazos.MODELO, "lote": BATCH,
        "microbatch": args.microbatch, "gpus": world, "compile": not args.no_compile,
        "codigo_sha256": hashlib.sha256(b"".join(p.read_bytes() for p in fuentes)).hexdigest(),
    }
    if (out / "resumen.json").exists():
        if main_rank:
            print(f"{out} ya está terminado; no se repite", flush=True)
        return

    resume = out / "resume.pt"
    state = torch.load(resume, map_location="cpu", weights_only=True) if resume.exists() else None
    if state is not None and state["config"] != config:
        changed = sorted(k for k in config if config[k] != state["config"].get(k))
        sys.exit(f"{resume} es de otra configuración ({', '.join(changed)})")

    torch.cuda.set_device(local)
    if world > 1:
        dist.init_process_group("nccl")
    tokenizer = datos.tokenizador()
    rows = datos.filas(0)
    assert total * BATCH <= datos.FILAS_MINIGOLFO == len(rows)
    val_rows = datos.filas(1)[:args.filas_val].astype(np.int64)  # filas 500.000 en adelante
    val_bytes = 0
    if main_rank:
        from tokenizers import Tokenizer

        textos = Tokenizer.from_file(str(tokenizer)).decode_batch(val_rows[:, 1:].tolist())
        val_bytes = sum(len(t.encode("utf-8")) for t in textos)

    torch.manual_seed(args.semilla)
    torch.set_float32_matmul_precision("high")
    net = brazos.construir(args.brazo).cuda()
    ddp = torch.nn.parallel.DistributedDataParallel(net, device_ids=[local]) if world > 1 else None
    forward = ddp or net
    if not args.no_compile:
        forward = torch.compile(forward)
    opt = build_optimizer(net, args.lr)
    params = sum(p.numel() for p in net.parameters())

    start, elapsed = 0, 0.0
    if state is not None:
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start, elapsed = state["step"], state["elapsed"]
        del state
    if main_rank:
        out.mkdir(parents=True, exist_ok=True)
        record_provenance(out, SimpleNamespace(data_dir=str(datos.DIR), tokenizer=str(tokenizer), experiment=E.name),
                          resumed=start > 0)
        print(f"{out.name}: {params:,} parámetros, {total} pasos, desde el {start}", flush=True)

    cuts = {round(total * f): round(f * 100) for f in CHECKPOINTS}
    log = open(out / "metrics.jsonl" if main_rank else os.devnull, "a")
    t0 = mark = time.time()
    window, steps_in_window = torch.zeros((), device="cuda"), 0
    estable, val, en_cortes = None, None, 0.0  # segundos en validar y guardar

    for step in range(start, total):
        if step == start + 10:  # tras la compilación, para estimar la velocidad
            torch.cuda.synchronize()
            estable = (step, time.time(), en_cortes)
        batch = torch.from_numpy(rows[step * BATCH: (step + 1) * BATCH].astype(np.int64))
        for g in opt.param_groups:
            g["lr"] = lr_at(step, total, args.lr)
        opt.zero_grad(set_to_none=True)
        chunks = batch[local::world].split(args.microbatch)
        for i, chunk in enumerate(chunks):
            chunk = chunk.cuda(non_blocking=True)
            sync = ddp.no_sync() if ddp is not None and i < len(chunks) - 1 else contextlib.nullcontext()
            with sync:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    logits = forward(chunk[:, :-1])
                    loss = F.cross_entropy(logits.float().flatten(0, 1), chunk[:, 1:].flatten())
                (loss * len(chunk) / len(batch) * world).backward()
            window += loss.detach() * len(chunk) / len(batch)
        torch.nn.utils.clip_grad_norm_(net.parameters(), CLIP)
        opt.step()

        done, steps_in_window = step + 1, steps_in_window + 1
        if done % 25 == 0 or done == total:
            mean = window.clone()
            if world > 1:
                dist.all_reduce(mean)
            mean = mean.item() / steps_in_window
            if not math.isfinite(mean):
                raise RuntimeError(f"pérdida no finita en el paso {done}")
            tps = steps_in_window * BATCH * datos.CTX / (time.time() - mark)
            line = {"paso": done, "tokens": done * BATCH * datos.CTX, "perdida": round(mean, 4),
                    "lr": lr_at(step, total, args.lr), "tokens_por_s": round(tps)}
            if main_rank:
                print(json.dumps(line), file=log, flush=True)
                print(line, flush=True)
            window, steps_in_window, mark = torch.zeros((), device="cuda"), 0, time.time()
        if done in cuts and main_rank:
            torch.cuda.synchronize()
            corte = time.time()
            val = validar(net, val_rows, val_bytes, args.microbatch)
            print(json.dumps({"paso": done, **val}), file=log, flush=True)
            print("checkpoint", done, val, flush=True)
            if not args.barrido:
                pct = f"ck_{cuts[done]:03d}"
                (out / "pesos").mkdir(exist_ok=True)
                torch.save(net.state_dict(), out / "pesos" / f"{pct}.pt")
                if args.brazo != "B":  # B no es un GPT-NeoX
                    brazos.guardar_hf(net, out / pct, tokenizer)
            tmp = resume.with_name("resume.tmp.pt")
            torch.save({"config": config, "model": net.state_dict(), "opt": opt.state_dict(),
                        "step": done, "elapsed": elapsed + time.time() - t0}, tmp)
            tmp.replace(resume)
            en_cortes += time.time() - corte

    if main_rank:
        torch.cuda.synchronize()
        seconds = elapsed + time.time() - t0
        tokens = total * BATCH * datos.CTX
        summary = {
            **config, "parcial": args.pasos is not None, "parametros": params, "tokens": tokens,
            "flops_6nd": 6 * params * tokens, **(val or {}), "gpu": torch.cuda.get_device_name(),
            "segundos": round(seconds), "horas_gpu": round(seconds * world / 3600, 2),
            "tokens_por_s": round(tokens / seconds),
            "tokens_por_s_estable": estable and round(  # solo entrenar: sin validar ni guardar
                (total - estable[0]) * BATCH * datos.CTX / (time.time() - estable[1] - (en_cortes - estable[2]))),
            "vram_max_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "torch": torch.__version__,
        }
        (out / "resumen.json").write_text(json.dumps(summary, indent=1) + "\n")
        resume.unlink(missing_ok=True)
        print(summary, flush=True)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
