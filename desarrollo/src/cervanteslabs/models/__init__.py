"""Modelos disponibles. La clave `model.kind` de la config elige uno.

Una variante nueva es una clase nueva (normalmente heredando de TinyLM), no un `if` en TinyLM.
"""
from ..config import build
from ..registry import resolve
from .looped import LoopedConfig, LoopedLM
from .tinylm import ModelConfig, TinyLM

MODELS = {"tinylm": TinyLM, "looped": LoopedLM}


def build_model(section: dict, vocab_size: int):
    """Devuelve (modelo, kind) a partir de la sección `model` de la config."""
    section = dict(section)
    kind = section.pop("kind", "tinylm")
    if "vocab_size" in section:
        raise ValueError("model.vocab_size no se escribe: sale del tokenizer")
    cls = resolve(kind, MODELS, "modelo")
    return cls(build(cls.Config, {**section, "vocab_size": vocab_size}, "model")), kind
