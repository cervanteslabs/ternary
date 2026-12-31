"""Looping: la pila de bloques se recorre varias veces con los mismos pesos.

Mismos parámetros que TinyLM y unas `loops` veces más cómputo en los bloques.
Con loops=1 es exactamente TinyLM (lo comprueba un test).
"""
from dataclasses import dataclass

from .tinylm import ModelConfig, TinyLM


@dataclass
class LoopedConfig(ModelConfig):
    loops: int = 1


class LoopedLM(TinyLM):
    Config = LoopedConfig

    def run_blocks(self, x, cos, sin):
        for _ in range(self.cfg.loops):
            x = super().run_blocks(x, cos, sin)
        return x
