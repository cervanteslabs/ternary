"""Entrenamiento. Uso:

    slm-train <config.yaml> [--mode ternary|fp|transition] [--set a.b=v ...] [--tag x]
    slm-train --resume runs/<experimento>/<run>
"""
import argparse
from pathlib import Path

import torch
import yaml

from ..checkpoint import save_run
from ..config import MODOS, load_config, to_dict
from ..evaluate import evaluate_run
from ..models import build_model
from ..quant import set_lambda, set_quant, size_report
from ..run import create_run_dir, record_provenance
from ..tasks import build_task, task_spec
from ..tokenizer import Tokenizer
from .loop import STATE, fit
from .schedules import lambda_at, lr_at


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("config", nargs="?")
    ap.add_argument("--mode", choices=MODOS, help="por defecto, la clave `mode` de la config (ternary)")
    ap.add_argument("--set", nargs="*", default=[], help="sobrescrituras, p. ej. train.steps=100")
    ap.add_argument("--tag", default="", help="sufijo para el nombre del run")
    ap.add_argument("--resume", metavar="RUN_DIR", help="continuar un run interrumpido")
    ap.add_argument("--stop-after", type=int, help="guardar estado y parar en este paso")
    args = ap.parse_args()

    if args.resume:
        if args.config or args.set or args.mode or args.tag:
            ap.error("--resume usa la config del run; no admite config, --set, --mode ni --tag")
        run = Path(args.resume)
        if not (run / STATE).exists():
            ap.error(f"no hay estado que reanudar en {run}")
        cfg = load_config(run / "config.yaml")
    else:
        if not args.config:
            ap.error("falta la config")
        cfg = load_config(args.config, args.set, args.mode)

    torch.manual_seed(cfg.train.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tokenizer(cfg.tokenizer)
    model, model_kind = build_model(cfg.model, tok.vocab_size)
    model.to(device)
    quant = to_dict(cfg)["quant"]
    set_quant(model, quant)
    spec = task_spec(cfg.task, cfg.experiment)
    task = build_task(spec, cfg.data_dir, tok, model.cfg.max_len)
    task.prepare(device)

    if not args.resume:
        name = f"{cfg.name}-{cfg.mode}-s{cfg.train.seed}{'-' + args.tag if args.tag else ''}"
        run = create_run_dir(cfg.experiment, name)
        (run / "config.yaml").write_text(yaml.safe_dump(to_dict(cfg), sort_keys=False, allow_unicode=True),
                                         encoding="utf-8")
    record_provenance(run, cfg, resumed=bool(args.resume))
    print(f"{run.name}: {size_report(model)}  {task.describe()}  tarea={spec}  device={device}")

    seconds = fit(model, task, cfg, run, device, resume=bool(args.resume), stop_after=args.stop_after)
    if seconds is None:
        return

    final_lam = lambda_at(cfg.mode, 1.0, cfg.quant)
    set_lambda(model, final_lam)
    save_run(run, model, tok, model_kind=model_kind, quant=quant, lam=final_lam, mode=cfg.mode,
             data_dir=cfg.data_dir, experiment=cfg.experiment, task=spec, eval_precision=cfg.eval.precision)
    (run / STATE).unlink(missing_ok=True)
    evaluate_run(run, device, extra={"train_seconds": seconds})
