"""Capa lineal cuantizable y utilidades para todo un modelo."""
import torch.nn as nn
import torch.nn.functional as F

from ..registry import resolve
from .ternary import quantize_activation, ternarize_weight

# Cuantizadores de pesos: f(w, escala, umbral) -> (trits, escala)
QUANTIZERS = {"ternary": ternarize_weight}


class BitLinear(nn.Linear):
    """nn.Linear sin bias con cuantización opcional.

    lam = 0  -> idéntica a una capa FP (el gemelo denso).
    lam = 1  -> pesos ternarios y activaciones INT8.
    0<lam<1  -> mezcla, para la transición progresiva FP -> ternario.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__(in_features, out_features, bias=False)
        self.lam = 1.0
        self.escala, self.umbral, self.bits_activacion = "media", 0.5, 8
        self.quantizer = ternarize_weight

    def ternarize(self):
        return self.quantizer(self.weight, self.escala, self.umbral)

    def forward(self, x):
        if self.lam == 0.0:
            return F.linear(x, self.weight)
        trits, scale = self.ternarize()
        w = self.weight + self.lam * (trits * scale - self.weight).detach()
        x = x + self.lam * (quantize_activation(x, self.bits_activacion) - x).detach().to(x.dtype)
        return F.linear(x, w)


def set_lambda(model: nn.Module, lam: float) -> None:
    for m in model.modules():
        if isinstance(m, BitLinear):
            m.lam = lam


def set_quant(model: nn.Module, quant: dict) -> None:
    """Aplica la sección `quant` de la config a todas las capas."""
    quantizer = resolve(quant.get("kind", "ternary"), QUANTIZERS, "cuantizador")
    for m in model.modules():
        if isinstance(m, BitLinear):
            m.quantizer = quantizer
            m.escala, m.umbral = quant["escala"], quant["umbral"]
            m.bits_activacion = quant["bits_activacion"]


def size_report(model: nn.Module) -> dict:
    """Parámetros y tamaño teórico: ternario a 2 bits/peso, resto a 8 bits."""
    ternary_ids = {id(m.weight) for m in model.modules() if isinstance(m, BitLinear)}
    ternary = sum(p.numel() for p in model.parameters() if id(p) in ternary_ids)
    total = sum(p.numel() for p in model.parameters())
    zeros = sum(
        int((m.ternarize()[0] == 0).sum())
        for m in model.modules() if isinstance(m, BitLinear)
    )
    return {
        "params_total": total,
        "params_ternarizables": ternary,
        "MB_ternario": round((ternary * 2 + (total - ternary) * 8) / 8e6, 3),
        "MB_fp16": round(total * 2 / 1e6, 3),
        "frac_ceros": round(zeros / max(ternary, 1), 3),
    }
