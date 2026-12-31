"""TinyLM cuyas BitLinear dispersan el error G = dL/dY en el backward. El forward no cambia.

s       dense | topk_token | topk_unified | random
r       fracción que se conserva: k = round(r * out) en cada capa
target  dónde se aplica: weight (grad de los pesos) | input (error que baja) | both

Con s=dense el código es exactamente el de BitLinear. topk_unified calcula solo las k filas
(y, hacia abajo, solo usa las k columnas), así que es la única variante que puede ahorrar tiempo.
"""
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from cervanteslabs.models import ModelConfig, TinyLM
from cervanteslabs.quant import BitLinear, quantize_activation

SELECCIONES = ("dense", "topk_token", "topk_unified", "random")
DESTINOS = ("weight", "input", "both")


def num_k(r: float, out: int) -> int:
    return max(1, round(r * out))


def columnas(g, k):
    """Las k columnas de G con mayor suma de |G|. vector_norm evita la copia en FP32 de `g.abs().float()`."""
    return torch.linalg.vector_norm(g, 1, 0, dtype=torch.float32).topk(k).indices


def _disperso(g, s, r):
    """S(G) con la forma de G (N x out)."""
    if s == "topk_token":
        idx = g.abs().topk(num_k(r, g.shape[-1]), dim=-1).indices
        return torch.zeros_like(g).scatter_(-1, idx, g.gather(-1, idx))
    return g * (torch.rand_like(g, dtype=torch.float32) < r) / r  # random


class _Lineal(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, s, r, target):
        y = F.linear(x, w)
        # Como autograd bajo autocast: el backward se calcula en la precisión de la salida.
        ctx.save_for_backward(x.to(y.dtype), w.to(y.dtype))
        ctx.tipos, ctx.modo = (x.dtype, w.dtype), (s, r, target)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        s, r, target = ctx.modo
        g, x2 = grad.reshape(-1, grad.shape[-1]), x.reshape(-1, x.shape[-1])
        pesos, entrada = target in ("weight", "both"), target in ("input", "both")
        if s == "topk_unified":
            cols = columnas(g, num_k(r, g.shape[1]))
            gk = g.index_select(1, cols)
            grad_w = torch.zeros_like(w).index_copy_(0, cols, gk.T @ x2) if pesos else g.T @ x2
            grad_x = gk @ w.index_select(0, cols) if entrada else g @ w
        else:
            sg = _disperso(g, s, r)
            grad_w = (sg if pesos else g).T @ x2
            grad_x = (sg if entrada else g) @ w
        return grad_x.reshape(x.shape).to(ctx.tipos[0]), grad_w.to(ctx.tipos[1]), None, None, None


class SparseLinear(BitLinear):
    def forward(self, x):
        if self.s == "dense":
            return super().forward(x)
        w = self.weight
        if self.lam != 0.0:  # el mismo STE que BitLinear
            trits, scale = self.ternarize()
            w = w + self.lam * (trits * scale - w).detach()
            x = x + self.lam * (quantize_activation(x, self.bits_activacion) - x).detach().to(x.dtype)
        dev = x.device.type
        if torch.is_autocast_enabled(dev):  # convertir una vez: forward y backward usan la misma copia
            tipo = torch.get_autocast_dtype(dev)
            x, w = x.to(tipo), w.to(tipo)
        return _Lineal.apply(x, w, self.s, self.r, self.target)


@dataclass
class SparseConfig(ModelConfig):
    s: str = "dense"
    r: float = 1.0
    target: str = "weight"


class SparseLM(TinyLM):
    Config = SparseConfig

    def __init__(self, cfg: SparseConfig):
        if cfg.s not in SELECCIONES or cfg.target not in DESTINOS or not 0 < cfg.r <= 1:
            raise ValueError(f"dispersión no válida: s={cfg.s} r={cfg.r} target={cfg.target}")
        super().__init__(cfg)
        for m in self.modules():
            if type(m) is BitLinear:
                m.__class__ = SparseLinear  # sin construir capas nuevas: no consume azar
                m.s, m.r, m.target = cfg.s, cfg.r, cfg.target
