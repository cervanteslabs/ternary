"""Examen del golfo: cada token se puntúa una vez y con el contexto de lm-eval 0.4.13."""
from pathlib import Path

from cervanteslabs.registry import load_file

ventanas = load_file(Path(__file__).resolve().parents[1] / "scripts/examen_golfo.py").ventanas


def test_cada_token_se_puntua_una_vez_con_su_contexto():
    doc = list(range(100, 112))
    vs = list(ventanas(doc, eos=1, ctx=5))
    assert [t for _, y in vs for t in y] == doc
    assert vs[0] == ([1, 100, 101, 102, 103], doc[:5])
    assert vs[-1] == ([106, 107, 108, 109, 110], [110, 111])  # la última reutiliza contexto
    for x, y in vs:
        assert x[len(x) - len(y):] == [([1] + doc)[doc.index(t)] for t in y]  # cada logit predice su token


def test_documento_corto_o_vacio():
    assert list(ventanas([7], eos=1, ctx=5)) == [([1], [7])]
    assert list(ventanas([], eos=1, ctx=5)) == []
