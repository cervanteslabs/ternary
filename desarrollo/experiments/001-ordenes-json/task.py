"""Puntuación propia del experimento 001: la respuesta es un JSON con la intención en "i"."""
import json

from cervanteslabs.tasks import PairsTask


def parse(s: str):
    try:
        v = json.loads(s)
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        return None


class Task(PairsTask):
    def is_correct(self, pred: str, gold: str) -> bool:
        return parse(pred) == json.loads(gold)

    def score(self, preds: list[str], golds: list[str]) -> dict:
        pairs = [(parse(p), json.loads(g)) for p, g in zip(preds, golds)]
        n = len(pairs)
        return {
            "exacto": sum(p == g for p, g in pairs) / n,
            "intencion": sum(p is not None and p.get("i") == g["i"] for p, g in pairs) / n,
            "json_valido": sum(p is not None for p, _ in pairs) / n,
            "n": n,
        }
