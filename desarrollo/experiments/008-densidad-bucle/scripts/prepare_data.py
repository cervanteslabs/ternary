"""Sonda de conocimiento: personas inventadas con atributos al azar (estilo bioS).

Deja en data/008-densidad-bucle/p<N>k/: personas.npy (índices de nombre y atributos),
sonda.json (listas y plantillas) y tokenizer.json (un token por palabra o valor).
El vocabulario es el mismo para cualquier población; las personas dependen de --semilla.

Uso (desde la raíz del repo):
    uv run python experiments/008-densidad-bucle/scripts/prepare_data.py --personas 50000
"""
import argparse
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer, models, pre_tokenizers

SALIDA = Path("data/008-densidad-bucle")
ESPECIALES = ["<pad>", "<bos>", "<sep>", "<eos>", "<unk>"]
N_NOMBRES, N_APELLIDOS = 400, 1000
MESES = ["enero", "febrero", "marzo", "abril", "mayo", "junio", "julio", "agosto",
         "septiembre", "octubre", "noviembre", "diciembre"]

# Cada frase da uno o varios atributos; {N} es el nombre completo (3 tokens).
PLANTILLAS = {
    "fecha": ["{N} nació el {dia} de {mes} de {año} .", "{N} vino al mundo el {dia} de {mes} de {año} ."],
    "ciudad": ["{N} es natural de {ciudad} .", "{N} pasó su infancia en {ciudad} ."],
    "universidad": ["{N} se formó en la {universidad} .", "{N} fue alumno de la {universidad} ."],
    "carrera": ["{N} se licenció en {carrera} .", "{N} cursó la carrera de {carrera} ."],
    "empresa": ["{N} trabaja en {empresa} .", "{N} tiene un empleo en {empresa} ."],
}
SILABAS = ["ba", "be", "bi", "bo", "ca", "ce", "co", "da", "de", "di", "do", "fa", "fe", "ga", "go",
           "la", "le", "li", "lo", "lu", "ma", "me", "mi", "mo", "na", "ne", "ni", "no", "pa", "pe",
           "ra", "re", "ri", "ro", "sa", "se", "si", "so", "ta", "te", "ti", "to", "va", "ve", "za"]


def _palabras(rng, n: int, usadas: set, prefijo: str = "") -> list[str]:
    """n pseudopalabras únicas (también entre categorías)."""
    out = []
    while len(out) < n:
        w = "".join(rng.choice(SILABAS, size=rng.integers(2, 4)))
        w = prefijo + w.capitalize()
        if w not in usadas:
            usadas.add(w)
            out.append(w)
    return out


def vocabulario() -> dict:
    """Listas fijas (semilla 0): no dependen de la población."""
    rng, usadas = np.random.default_rng(0), set()
    return {
        "nombres": _palabras(rng, N_NOMBRES, usadas),
        "apellidos": _palabras(rng, N_APELLIDOS, usadas),
        "atributos": {
            "dia": [str(d) for d in range(1, 29)],
            "mes": MESES,
            "año": [str(a) for a in range(1925, 2025)],
            "ciudad": _palabras(rng, 200, usadas),
            "universidad": _palabras(rng, 300, usadas, "Universidad-"),
            "carrera": _palabras(rng, 100, usadas, "Grado-"),
            "empresa": _palabras(rng, 256, usadas, "Empresa-"),
        },
        "plantillas": PLANTILLAS,
    }


def tokenizer(voc: dict) -> Tokenizer:
    palabras = {w for ps in voc["plantillas"].values() for p in ps for w in p.split() if not w.startswith("{")}
    tokens = ESPECIALES + sorted(palabras) + voc["nombres"] + voc["apellidos"]
    for opciones in voc["atributos"].values():
        tokens += opciones
    assert len(tokens) == len(set(tokens)), "hay tokens repetidos"
    tok = Tokenizer(models.WordLevel({t: i for i, t in enumerate(tokens)}, unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return tok


def personas(voc: dict, n: int, semilla: int) -> np.ndarray:
    """(n, 3 + atributos): nombre, apellido1, apellido2 (combinación única) y un índice por atributo."""
    rng = np.random.default_rng(semilla)
    vistos, filas = set(), []
    while len(filas) < n:
        nombre = (int(rng.integers(N_NOMBRES)), int(rng.integers(N_APELLIDOS)), int(rng.integers(N_APELLIDOS)))
        if nombre not in vistos:
            vistos.add(nombre)
            filas.append(nombre)
    cols = [np.array(filas)]
    cols += [rng.integers(len(o), size=(n, 1)) for o in voc["atributos"].values()]
    return np.concatenate(cols, axis=1).astype(np.int16)


def preparar(salida: Path, n: int, semilla: int = 0) -> Path:
    salida.mkdir(parents=True, exist_ok=True)
    voc = vocabulario()
    tokenizer(voc).save(str(salida / "tokenizer.json"))
    (salida / "sonda.json").write_text(json.dumps(voc, ensure_ascii=False, indent=1), encoding="utf-8")
    np.save(salida / "personas.npy", personas(voc, n, semilla))
    return salida


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--personas", type=int, required=True)
    ap.add_argument("--semilla", type=int, default=0)
    args = ap.parse_args()
    nombre = f"p{args.personas // 1000}k" if args.personas % 1000 == 0 else f"p{args.personas}"
    print(preparar(SALIDA / nombre, args.personas, args.semilla))


if __name__ == "__main__":
    main()
