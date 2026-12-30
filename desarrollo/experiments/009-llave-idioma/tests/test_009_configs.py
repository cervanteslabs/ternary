"""Tests de las piezas de este experimento."""
from pathlib import Path

from cervanteslabs.config import load_config

E = Path(__file__).resolve().parents[1]


def test_las_configs_son_de_este_experimento():
    for config in E.glob("configs/*.yaml"):
        assert load_config(config).experiment == E.name
