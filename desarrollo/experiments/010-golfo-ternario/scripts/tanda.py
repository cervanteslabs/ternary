"""Toda la tanda del 010: datos, barrido de lr a 50M, el mejor lr a 500M y examen. Para T y B.

    uv run --group golfo python experiments/010-golfo-ternario/scripts/tanda.py --prueba   # minutos: VRAM, velocidad, horas
    uv run --group golfo python experiments/010-golfo-ternario/scripts/tanda.py

Repetir el comando continúa donde se quedó.
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

import torch

E = Path(__file__).resolve().parents[1]
RAIZ = E.parents[1]
sys.path[:0] = [str(E / "piezas"), str(E / "scripts")]
from train import nombre  # noqa: E402

LRS = (6e-4, 12e-4, 24e-4, 48e-4)
BARRIDO, LARGA, PRUEBA_PASOS = 50e6, 500e6, 40


def entrenar(args, brazo, lr, tokens, extra=(), pasos=None):
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={args.gpus}",
           str(E / "scripts" / "train.py"), "--brazo", brazo, "--lr", str(lr), "--tokens", str(tokens),
           "--microbatch", str(args.microbatch), *extra]
    if pasos:
        cmd += ["--pasos", str(pasos)]
    subprocess.run(cmd, cwd=RAIZ, check=True)
    run = RAIZ / "runs" / E.name / nombre(brazo, tokens, lr, 101, pasos)
    return run, json.loads((run / "resumen.json").read_text())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--brazos", nargs="+", default=["T", "B"], choices=["T", "B"])
    ap.add_argument("--gpus", type=int, default=torch.cuda.device_count())
    ap.add_argument("--microbatch", type=int, default=16, help="8 en una GPU de 12 GB")
    ap.add_argument("--prueba", action="store_true", help="solo unos pasos por brazo")
    args = ap.parse_args()
    subprocess.run([sys.executable, str(E / "scripts" / "prepare_data.py")], cwd=RAIZ, check=True)

    if args.prueba:
        horas = 0.0
        for brazo in args.brazos:
            # la prueba se mide cada vez: se borra la anterior
            shutil.rmtree(RAIZ / "runs" / E.name / nombre(brazo, BARRIDO, LRS[0], 101, PRUEBA_PASOS), ignore_errors=True)
            _, r = entrenar(args, brazo, LRS[0], BARRIDO, ["--barrido"], pasos=PRUEBA_PASOS)
            h = (len(LRS) * BARRIDO + LARGA) / r["tokens_por_s_estable"] / 3600
            horas += h
            print(f"{brazo}: {r['tokens_por_s_estable']:,} tokens/s, {r['vram_max_gb']} GiB por GPU, ~{h:.1f} h")
        print(f"tanda completa: ~{horas:.1f} h con {args.gpus} GPU, sin contar validación, guardado ni examen")
        return

    for brazo in args.brazos:
        perdidas = {lr: entrenar(args, brazo, lr, BARRIDO, ["--barrido"])[1]["val_loss"] for lr in LRS}
        mejor = min(perdidas, key=perdidas.get)
        print(f"{brazo}: pérdida de validación por lr {perdidas}; elegido {mejor}", flush=True)
        if mejor in (LRS[0], LRS[-1]):
            print(f"AVISO: el mejor lr de {brazo} está en un extremo del barrido", flush=True)
        run, _ = entrenar(args, brazo, mejor, LARGA)
        subprocess.run([sys.executable, str(E / "scripts" / "examen.py"), str(run)], cwd=RAIZ, check=True)


if __name__ == "__main__":
    main()
