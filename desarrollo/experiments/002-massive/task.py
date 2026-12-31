"""Puntuación del 002: intención, JSON completo y JSON completo en las frases que llevan datos."""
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
        con_datos = [(p, g) for p, g in pairs if len(g) > 1]
        return {
            "exacto": sum(p == g for p, g in pairs) / n,
            "intencion": sum(p is not None and p.get("i") == g["i"] for p, g in pairs) / n,
            "exacto_con_datos": sum(p == g for p, g in con_datos) / max(len(con_datos), 1),
            "json_valido": sum(p is not None for p, _ in pairs) / n,
            "n": n,
        }
