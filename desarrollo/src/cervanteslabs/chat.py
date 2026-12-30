"""Probar un modelo a mano. Uso: slm-chat runs/<exp>/<run> ["una orden"]"""
import argparse

import torch

from .checkpoint import load_run
from .generate import generate


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("run_dir")
    ap.add_argument("text", nargs="*")
    args = ap.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, tok, _ = load_run(args.run_dir, device)
    if args.text:
        print(generate(model, tok, [" ".join(args.text)])[0])
        return
    print("Escribe una orden (línea vacía para salir).")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if not line:
            break
        print(generate(model, tok, [line])[0])


if __name__ == "__main__":
    main()
