"""Baja el tokenizador y los ficheros 0 (entrenamiento) y 1 (validación) a data/parametro-golfo/.

Uso (desde desarrollo/): uv run python experiments/010-golfo-ternario/scripts/prepare_data.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "piezas"))
import datos  # noqa: E402

if __name__ == "__main__":
    print(datos.tokenizador(), datos.fichero(0), datos.fichero(1), sep="\n")
