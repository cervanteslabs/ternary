"""BPB de un run en el examen oficial de Parámetro golfo (v1.2): 600 documentos que no salen del entrenamiento.

    uv run python scripts/examen_golfo.py runs/<experimento>/<run> [más runs...]

Puntúa como sus tareas de lm-eval 0.4.13 (loglikelihood_rolling): <eos> delante de cada documento, ventanas
de 1000 tokens, cada token una sola vez; BPB = bits totales / bytes totales de cada lengua.
Ponderado: 0,4 es + 0,2 (ca + gl + eu). Escribe examen.json en cada run.
El examen se baja una vez a data/parametro-golfo/examen/ (fijado a un commit y comprobado por sha256).
"""
import hashlib
import json
import math
import sys
import urllib.request
from pathlib import Path

import torch
import torch.nn.functional as F

from cervanteslabs.checkpoint import load_run
from cervanteslabs.precision import autocast

DIR = Path("data/parametro-golfo/examen/data")
URL = ("https://raw.githubusercontent.com/cervanteslabs/parametro-golfo/"
       "9f8b661692b4b3645f1bfcb6b1c5ce587bda2866/evals/bpb_heldout/data/")
SHA256 = {
    "es": "6e8e2a54ae3acd575c171f1bcd84b0a3aca7400c429b2d91d504f42440d37cb6",
    "ca": "93d476182c719433d62741b1cae1073cea66f5c3c76eb245d2503966db87c388",
    "gl": "3df312d413ad8e02b1e9cd036c0835cac34f8408683e27f5538258b8ec3785cd",
    "eu": "d6a202641068d091a871a7a8447bbac744c021c017a72e870c5f2be5ed340e69",
}
PESOS = {"es": 0.4, "ca": 0.2, "gl": 0.2, "eu": 0.2}
CTX, LOTE = 1000, 16


def documentos(lengua: str) -> list[str]:
    f = DIR / f"bpb_{lengua}.jsonl"
    if not f.exists():
        DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL + f.name, f)
    datos = f.read_bytes()
    if hashlib.sha256(datos).hexdigest() != SHA256[lengua]:
        raise ValueError(f"{f} no es el del examen v1.2")
    return [json.loads(linea)["text"] for linea in datos.decode("utf-8").split("\n") if linea]


def ventanas(tokens: list[int], eos: int, ctx: int = CTX):
    """(entrada, objetivo): se puntúan los len(objetivo) últimos logits de la entrada."""
    if not tokens:
        return
    n = min(ctx, len(tokens))
    yield [eos, *tokens[:n - 1]], tokens[:n]
    while n < len(tokens):
        fin = min(len(tokens), n + ctx)
        yield tokens[fin - ctx - 1:fin - 1], tokens[n:fin]
        n = fin


@torch.no_grad()
def bpb(model, tok, textos: list[str], device: str, precision: str, ctx: int = CTX) -> float:
    vs = [v for doc in tok.encode_batch(textos) for v in ventanas(doc, tok.eos, ctx)]
    nats = 0.0
    for i in range(0, len(vs), LOTE):
        lote = vs[i:i + LOTE]
        ancho = max(len(x) for x, _ in lote)
        # relleno por la derecha: el modelo es causal y no lo ve ninguna posición puntuada
        x = torch.tensor([x + [tok.pad] * (ancho - len(x)) for x, _ in lote], device=device)
        with autocast(device, precision):
            logits = model(x)
        for fila, (entrada, y) in zip(logits, lote):
            pred = fila[len(entrada) - len(y):len(entrada)].float()
            nats += F.cross_entropy(pred, torch.tensor(y, device=device), reduction="sum").item()
    return nats / sum(len(t.encode("utf-8")) for t in textos) / math.log(2)


def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    textos = {L: documentos(L) for L in PESOS}
    for run in map(Path, sys.argv[1:]):
        model, tok, ck = load_run(run, device)
        if model.cfg.max_len != CTX:
            raise ValueError(f"{run.name}: el examen se puntúa con contexto {CTX}, no {model.cfg.max_len}")
        precision = ck.get("eval_precision", "fp32")
        r = {L: round(bpb(model, tok, textos[L], device, precision), 5) for L in PESOS}
        r["ponderado"] = round(sum(PESOS[L] * r[L] for L in PESOS), 5)
        (run / "examen.json").write_text(json.dumps({"version": "v1.2", "precision": precision, "bpb": r}, indent=2))
        print(run.name, r, flush=True)


if __name__ == "__main__":
    main()
