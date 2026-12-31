"""Convierte MASSIVE es-ES (Amazon, CC BY 4.0) en pares {text, answer}.

Uso (desde la raíz del repo): uv run python experiments/002-massive/scripts/prepare_data.py
La respuesta es un JSON con la intención en "i" y los datos marcados en la frase:
    "despiértame a las ocho"  ->  {"i":"alarm_set","time":"ocho"}
Si un tipo de dato aparece dos veces, su valor es una lista.
"""
import io
import json
import random
import re
import tarfile
import urllib.request
from pathlib import Path

URL = "https://amazon-massive-nlu-dataset.s3.amazonaws.com/amazon-massive-dataset-1.1.tar.gz"
ORIGEN = Path("data/massive")
SALIDA = Path("data/002-massive")
PARTICIONES = {"train": "train", "dev": "val", "test": "test_massive"}
DATO = re.compile(r"\[(\w+) : ([^\]]*)\]")


def descargar() -> list[dict]:
    paquete = ORIGEN / "massive.tar.gz"
    if not paquete.exists():
        ORIGEN.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(URL, paquete)
    with tarfile.open(paquete) as tar:  # se lee en memoria, sin extraer al disco
        f = tar.extractfile("1.1/data/es-ES.jsonl")
        return [json.loads(linea) for linea in io.TextIOWrapper(f, encoding="utf-8")]


def respuesta(fila: dict) -> str:
    datos = {}
    for tipo, valor in DATO.findall(fila["annot_utt"]):
        datos.setdefault(tipo, []).append(valor.strip())
    r = {"i": fila["intent"], **{k: v[0] if len(v) == 1 else v for k, v in datos.items()}}
    return json.dumps(r, ensure_ascii=False, separators=(",", ":"))


def main():
    filas = descargar()
    SALIDA.mkdir(parents=True, exist_ok=True)
    for particion, nombre in PARTICIONES.items():
        pares = [{"text": f["utt"], "answer": respuesta(f)} for f in filas if f["partition"] == particion]
        if nombre == "val":  # el bucle solo mira las 512 primeras: que sean una muestra
            random.Random(0).shuffle(pares)
        (SALIDA / f"{nombre}.jsonl").write_text(
            "".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pares), encoding="utf-8")
        print(f"{nombre:14} {len(pares):6} ejemplos")


if __name__ == "__main__":
    main()
