"""Datos y tokenizador oficiales de Parámetro golfo en data/parametro-golfo/."""
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

DATASET = "rubenfb23/parametro-golfo-train"
REVISION = "afaac338583a34e7437504a26f2bfb12f7424285"
CTX, FILAS_MINIGOLFO = 1000, 500_000
DIR = Path("data/parametro-golfo")
TOKENIZADOR = DIR / "tokenizer.json"
_URL_TOKENIZADOR = ("https://raw.githubusercontent.com/cervanteslabs/parametro-golfo/cdff367/"
                    "tokenizer/spanislm-16k-baseline/tokenizer.json")
_SHA_TOKENIZADOR = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"


def fichero(i: int) -> Path:
    nombre = f"data/train-{i:05d}-of-00004.parquet"
    if not (DIR / nombre).exists():
        hf_hub_download(DATASET, nombre, repo_type="dataset", revision=REVISION, local_dir=DIR)
    return DIR / nombre


def tokenizador() -> Path:
    if not TOKENIZADOR.exists():
        DIR.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(_URL_TOKENIZADOR, TOKENIZADOR)
    if hashlib.sha256(TOKENIZADOR.read_bytes()).hexdigest() != _SHA_TOKENIZADOR:
        raise ValueError(f"{TOKENIZADOR} no es el tokenizador oficial")
    return TOKENIZADOR


def filas(i: int) -> np.ndarray:
    """Filas de 1.001 tokens del fichero i, en su orden."""
    col = pq.read_table(fichero(i), columns=["tokens"]).column("tokens").combine_chunks()
    return col.flatten().to_numpy().reshape(-1, CTX + 1)
