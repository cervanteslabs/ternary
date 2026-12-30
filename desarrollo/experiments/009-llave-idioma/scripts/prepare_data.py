"""Filas de cada lengua y mezclas de la fase 0, sacadas del minigolfo, en data/009-llave-idioma/.

Deja:
  es.npy (98.000 filas), eu.npy y ca.npy (49.000): las primeras de esa lengua en las filas 0-489.999.
  val.npy y val_lang.npy: las filas 490.000-499.999 (todas las lenguas), nunca usadas para entrenar.
  <mezcla>/mezcla.json: cuántas filas de cada lengua usa cada brazo (siempre las primeras).
  tokenizer.json: el del golfo + <pad> y <sep> al final (ids 16384 y 16385, no aparecen en los datos),
  porque el envoltorio del repo los exige.

Uso (desde la raíz del repo): uv run python experiments/009-llave-idioma/scripts/prepare_data.py
"""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

GOLFO = Path("data/parametro-golfo")
SALIDA = Path("data/009-llave-idioma")
N_ENTRENO = 490_000
FILAS = {"es": 98_000, "eu": 49_000, "ca": 49_000}
MEZCLAS = {
    "es": {"es": 49_000}, "es2": {"es": 98_000}, "eu": {"eu": 49_000}, "ca": {"ca": 49_000},
    "es+eu": {"es": 49_000, "eu": 49_000}, "es+ca": {"es": 49_000, "ca": 49_000},
}


def tokenizer_con_especiales():
    tok = json.loads((GOLFO / "tokenizer.json").read_text(encoding="utf-8"))
    n = len(tok["model"]["vocab"])
    for i, t in enumerate(("<pad>", "<sep>")):
        tok["added_tokens"].append({"id": n + i, "content": t, "single_word": False, "lstrip": False,
                                    "rstrip": False, "normalized": False, "special": True})
    (SALIDA / "tokenizer.json").write_text(json.dumps(tok, ensure_ascii=False), encoding="utf-8")


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    f = pq.ParquetFile(GOLFO / "data/train-00000-of-00004.parquet")
    t = f.read(columns=["tokens", "lang"])
    lang = np.array(t["lang"].to_pylist())
    tokens = t["tokens"].combine_chunks().flatten().to_numpy().reshape(len(lang), -1)

    for L, n in FILAS.items():
        idx = np.flatnonzero(lang[:N_ENTRENO] == L)[:n]
        assert len(idx) == n, f"solo hay {len(idx)} filas de {L}"
        np.save(SALIDA / f"{L}.npy", tokens[idx])
    np.save(SALIDA / "val.npy", tokens[N_ENTRENO:])
    np.save(SALIDA / "val_lang.npy", lang[N_ENTRENO:])
    for nombre, mezcla in MEZCLAS.items():
        (SALIDA / nombre).mkdir(exist_ok=True)
        (SALIDA / nombre / "mezcla.json").write_text(json.dumps(mezcla) + "\n")
    tokenizer_con_especiales()
    print({L: n for L, n in FILAS.items()}, "val", len(lang) - N_ENTRENO, "filas")


if __name__ == "__main__":
    main()
