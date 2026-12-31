"""Puntuación por JSON del experimento 001."""
from pathlib import Path

from cervanteslabs.tasks import build_task, task_spec

RAIZ = Path(__file__).resolve().parents[3]


def test_la_tarea_del_experimento_001_puntua_json(monkeypatch):
    monkeypatch.chdir(RAIZ)
    spec = task_spec("auto", "001-ordenes-json")
    task = build_task(spec, "no-hace-falta", None, 8)
    s = task.score(['{"a":1,"i":"x"}', "basura"], ['{"i":"x","a":1}', '{"i":"y"}'])
    assert s == {"exacto": 0.5, "intencion": 0.5, "json_valido": 0.5, "n": 2}
