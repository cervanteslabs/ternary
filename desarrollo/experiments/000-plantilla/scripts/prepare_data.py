"""Deja train.jsonl, val.jsonl y test_*.jsonl ({"text", "answer"}) en data/000-plantilla/.

Uso (desde la raíz del repo): uv run python experiments/000-plantilla/scripts/prepare_data.py
"""
from pathlib import Path

SALIDA = Path("data/000-plantilla")


def main():
    raise NotImplementedError("escribir aquí la preparación de datos")


if __name__ == "__main__":
    main()
