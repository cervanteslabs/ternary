"""BPB en el examen de Parámetro golfo de los checkpoints de un run del 010 (puntúa como scripts/examen_golfo.py).

    uv run --group golfo python experiments/010-golfo-ternario/scripts/examen.py runs/010-golfo-ternario/<run>
    uv run --group golfo python experiments/010-golfo-ternario/scripts/examen.py --publicado   # D: debe dar 1,1688

El envío oficial al golfo usa sus herramientas (evals/bpb_heldout) sobre las carpetas ck_XXX.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import torch

E = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(E / "piezas"), str(E.parents[1] / "scripts")]
import brazos  # noqa: E402
import datos  # noqa: E402
from examen_golfo import PESOS, bpb, documentos  # noqa: E402

PUBLICADO = ("rubenfb23/parametro-golfo-baseline", "c189f59ea71dba6ea6024bca417bad80d575182a")


class Tok:
    """Lo que necesita el examen. El relleno va a la derecha y no se puntúa: vale <eos>."""
    eos = pad = 1

    def __init__(self):
        from tokenizers import Tokenizer

        self.tok = Tokenizer.from_file(str(datos.tokenizador()))

    def encode_batch(self, textos):
        return [e.ids for e in self.tok.encode_batch(textos, add_special_tokens=False)]


def puntuar(net, tok, device):
    net.to(device).eval()
    r = {L: round(bpb(net, tok, documentos(L), device, "bf16"), 5) for L in PESOS}
    r["ponderado"] = round(sum(PESOS[L] * r[L] for L in PESOS), 5)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="*", type=Path)
    ap.add_argument("--publicado", action="store_true", help="los pesos publicados del baseline")
    args = ap.parse_args()
    if not args.runs and not args.publicado:
        ap.error("indica un run o --publicado")
    runs = [r.resolve() for r in args.runs]
    os.chdir(E.parents[1])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = Tok()

    if args.publicado:
        from transformers import GPTNeoXForCausalLM

        hf = GPTNeoXForCausalLM.from_pretrained(PUBLICADO[0], revision=PUBLICADO[1], dtype=torch.float32)
        net = brazos.construir("D")
        net.load_state_dict(brazos.desde_neox(hf.state_dict()))
        print("D publicado", puntuar(net, tok, device), flush=True)

    for run in runs:
        brazo = json.loads((run / "resumen.json").read_text())["brazo"]
        resultado = {}
        for pesos in sorted((run / "pesos").glob("ck_*.pt")):
            net = brazos.construir(brazo)
            net.load_state_dict(torch.load(pesos, map_location="cpu", weights_only=True))
            resultado[pesos.stem] = puntuar(net, tok, device)
            print(run.name, pesos.stem, resultado[pesos.stem], flush=True)
            (run / "examen.json").write_text(json.dumps({"version": "v1.2", "precision": "bf16",
                                                         "bpb": resultado}, indent=2) + "\n")


if __name__ == "__main__":
    main()
