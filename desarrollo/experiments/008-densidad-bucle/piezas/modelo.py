"""Modelos de la sonda del 008. Embedding (y cabeza, atada) congelado: todo lo aprendido queda en los trits.

Las llaves no añaden nada guardado: el signo sale de una semilla y la ventana no tiene parámetros.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from cervanteslabs.models import LoopedConfig, LoopedLM


class SondaLM(LoopedLM):
    """LoopedLM (loops=1 es TinyLM) con el embedding aleatorio de la inicialización, sin entrenar."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.embed.weight.requires_grad_(False)


@dataclass
class SignoConfig(LoopedConfig):
    semilla_llave: int = 0


def bloque_con_signo(block, x, cos, sin, signo):
    """Block.forward con la entrada de relu² multiplicada por `signo` (±1 por neurona de la FFN)."""
    x = x + block.attn(block.norm1(x), cos, sin)
    ff = block.ff
    return x + ff.down(ff.sub_norm(F.relu(ff.up(block.norm2(x)) * signo).square()))


class SondaSigno(SondaLM):
    """Bucle con llave de signo: en las pasadas 2.ª y siguientes, cada neurona de la FFN se activa
    con el patrón contrario (−w) si su signo es −1. Signos al azar, fijos, uno por bloque y neurona."""
    Config = SignoConfig

    def __init__(self, cfg):
        super().__init__(cfg)
        g = torch.Generator().manual_seed(cfg.semilla_llave)
        signos = torch.randint(2, (cfg.n_layers, cfg.d_ff), generator=g).float() * 2 - 1
        self.register_buffer("signos", signos, persistent=False)  # se regeneran de la semilla

    def run_blocks(self, x, cos, sin):
        for paso in range(self.cfg.loops):
            for i, block in enumerate(self.blocks):
                x = block(x, cos, sin) if paso == 0 else bloque_con_signo(block, x, cos, sin, self.signos[i])
        return x


@dataclass
class VentanaConfig(LoopedConfig):
    x_extra: int = 0             # X: desplazamiento de la ventana en cada pasada


class SondaVentana(SondaLM):
    """Bucle con llave de ventana (N+X): dentro del bucle el residual mide N + (loops−1)·X.
    La pasada t lee y escribe las dimensiones t·X … t·X+N−1 con los mismos pesos.
    El embedding escribe en la primera ventana y la cabeza lee la de la última pasada."""
    Config = VentanaConfig

    def run_blocks(self, x, cos, sin):
        n, dx = self.cfg.d_model, self.cfg.x_extra
        r = F.pad(x, (0, (self.cfg.loops - 1) * dx))
        for paso in range(self.cfg.loops):
            o = paso * dx
            w = r[..., o:o + n]
            for block in self.blocks:
                w = block(w, cos, sin)
            r = torch.cat([r[..., :o], w, r[..., o + n:]], dim=-1)
        return r[..., o:o + n]
