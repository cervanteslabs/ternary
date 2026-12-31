"""El bucle de entrenamiento. No sabe qué modelo ni qué tarea entrena.

Necesita: un modelo (ids -> logits) y una tarea (sample_batch, val_batch). Guarda cada
`save_every` pasos un estado completo (state.pt) desde el que continuar dando el mismo
resultado que sin interrupción.
"""
import json
import os
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from ..config import Config
from ..precision import autocast
from ..quant import set_lambda
from ..registry import resolve
from ..tasks import IGNORAR
from .checkpointing import activar_checkpoint
from .optimizers import OPTIMIZERS
from .schedules import lambda_at, lr_at

STATE = "state.pt"


def make_optimizer(model, cfg: Config, device: str):
    factory = resolve(cfg.train.optimizer, OPTIMIZERS, "optimizador")
    return factory(model, cfg, device, **cfg.train.optim_args)


def _save_state(run: Path, model, opt, sampler, step: int, seconds: float, device: str) -> None:
    state = {"model": model.state_dict(), "opt": opt.state_dict(), "sampler": sampler.get_state(),
             "rng": torch.get_rng_state(), "step": step, "seconds": seconds,
             "cuda_rng": torch.cuda.get_rng_state() if device == "cuda" else None}
    tmp = run / (STATE + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, run / STATE)  # atómico: un corte a medias no deja un estado roto


def fit(model, task, cfg: Config, run: Path, device: str, resume: bool = False,
        stop_after: int | None = None) -> float | None:
    """Entrena. Devuelve los segundos totales, o None si paró antes de terminar (stop_after)."""
    tc = cfg.train
    if tc.checkpoint:
        activar_checkpoint(model)
    if tc.compile:
        model.compile()  # en sitio: los pesos conservan sus nombres
    opt = make_optimizer(model, cfg, device)
    sampler = torch.Generator().manual_seed(tc.seed)
    first, previous = 0, 0.0
    metrics = run / "metrics.jsonl"

    if resume:
        state = torch.load(run / STATE, map_location="cpu", weights_only=True)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        sampler.set_state(state["sampler"])
        torch.set_rng_state(state["rng"])
        if device == "cuda" and state["cuda_rng"] is not None:
            torch.cuda.set_rng_state(state["cuda_rng"])
        first, previous = state["step"], state["seconds"]
        # Las líneas posteriores al estado guardado se van a repetir: fuera.
        lines = [l for l in metrics.read_text().splitlines() if json.loads(l)["step"] < first]
        metrics.write_text("".join(l + "\n" for l in lines))
        print(f"reanudando desde el paso {first}")

    def forward_loss(inputs, targets):
        with autocast(device, tc.precision):
            logits = model(inputs)
        return F.cross_entropy(logits.float().flatten(0, 1), targets.flatten(), ignore_index=IGNORAR)

    total, t0 = tc.steps, time.time()
    with open(metrics, "a" if resume else "w") as log:
        for step in range(first, total):
            model.train()
            frac = step / total
            lam = lambda_at(cfg.mode, frac, cfg.quant)
            set_lambda(model, lam)
            lr = lr_at(step, total, tc.warmup, tc.lr, tc.lr_floor)
            for g in opt.param_groups:
                g["lr"] = lr
            if frac >= tc.wd_off_at:  # receta BitNet: sin weight decay al final
                opt.param_groups[0]["weight_decay"] = 0.0

            loss = forward_loss(*task.sample_batch(sampler, tc.batch_size))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            opt.step()

            seconds = previous + time.time() - t0
            if step % tc.log_every == 0 or step == total - 1:
                model.eval()
                with torch.no_grad():
                    val = forward_loss(*task.val_batch()).item()
                rec = {"step": step, "loss": round(loss.item(), 5), "val_loss": round(val, 5),
                       "lr": lr, "lam": lam, "s": round(seconds, 1), **getattr(opt, "stats", dict)()}
                log.write(json.dumps(rec) + "\n")
                log.flush()
                print(rec)

            done = step + 1
            stopping = stop_after is not None and done >= stop_after and done < total
            if stopping or (tc.save_every and done % tc.save_every == 0 and done < total):
                _save_state(run, model, opt, sampler, done, seconds, device)
            if stopping:
                print(f"parado en el paso {done}; para seguir: slm-train --resume {run}")
                return None

    return round(previous + time.time() - t0, 1)
