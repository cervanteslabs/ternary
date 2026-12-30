"""TinyLM con los productos de las BitLinear en FP4 simulado.

fp4         qué va en FP4, por letras: f activaciones del forward, e error del gradiente de entrada,
            w gradiente de pesos (activación y error). "" = como siempre.
hadamard    rotar los operandos del gradiente de pesos antes de cuantizarlos.
bf16_bloques  bloques del final que se quedan como siempre.

Con mode: ternary los pesos ya caben exactos en FP4 y no se cuantizan; con mode: fp, en bloques de 16x16.
"""
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from cervanteslabs.models import ModelConfig, TinyLM
from cervanteslabs.quant import BitLinear, quantize_activation
from cervanteslabs.registry import load_file

# Por ruta, para que las piezas funcionen también desde la copia que hace lanzar.sh.
q = load_file(Path(__file__).with_name("fp4.py"))


class _Lineal(torch.autograd.Function):
    """y = x W^T. El gradiente respecto a x y a w pasa por la cuantización como si fuera la identidad."""

    @staticmethod
    def forward(ctx, x, w, ternario, bits, flags, rotar):
        if "f" in flags:
            xf = q.fp4(x)
        else:
            xf = quantize_activation(x, bits) if ternario else x
        wf = q.fp4_2d(w) if "f" in flags and not ternario else w
        dev = x.device.type
        tipo = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else w.dtype
        y = F.linear(xf.to(tipo), wf.to(tipo))
        we = q.fp4_2d(w) if "e" in flags and not ternario else w
        # El gradiente de pesos en FP4 parte de la activación sin cuantizar, como en la receta de NVIDIA.
        ctx.save_for_backward((x if "w" in flags else xf).to(y.dtype), we.to(y.dtype))
        ctx.modo, ctx.tipos = (flags, rotar), (x.dtype, w.dtype)
        return y

    @staticmethod
    def backward(ctx, grad):
        x, w = ctx.saved_tensors
        flags, rotar = ctx.modo
        g, x2 = grad.reshape(-1, grad.shape[-1]), x.reshape(-1, x.shape[-1])
        grad_x = (q.fp4(g, estocastico=True).to(g.dtype) if "e" in flags else g) @ w
        if "w" in flags:
            a, b = g.T, x2.T  # (salidas, tokens) y (entradas, tokens): se suma sobre los tokens
            if rotar:
                a, b = q.hadamard(a), q.hadamard(b)
            grad_w = q.fp4(a, estocastico=True).to(g.dtype) @ q.fp4(b).to(g.dtype).T
        else:
            grad_w = g.T @ x2
        return grad_x.reshape(x.shape).to(ctx.tipos[0]), grad_w.to(ctx.tipos[1]), None, None, None, None


class FP4Linear(BitLinear):
    def forward(self, x):
        if not self.fp4:
            return super().forward(x)
        if self.lam not in (0.0, 1.0):
            raise ValueError("FP4 no admite la transición: usar mode ternary o fp")
        w = self.weight
        if self.lam:
            trits, scale = self.ternarize()
            w = w + (trits * scale - w).detach()
        return _Lineal.apply(x, w, self.lam == 1.0, self.bits_activacion, self.fp4, self.hadamard)


@dataclass
class FP4Config(ModelConfig):
    fp4: str = ""
    hadamard: bool = True
    bf16_bloques: int = 1


class FP4LM(TinyLM):
    Config = FP4Config

    def __init__(self, cfg: FP4Config):
        if set(cfg.fp4) - set("few") or not 0 <= cfg.bf16_bloques <= cfg.n_layers:
            raise ValueError(f"FP4 no válido: fp4={cfg.fp4!r} bf16_bloques={cfg.bf16_bloques}")
        super().__init__(cfg)
        for i, block in enumerate(self.blocks):
            flags = cfg.fp4 if i < cfg.n_layers - cfg.bf16_bloques else ""
            for m in block.modules():
                if type(m) is BitLinear:
                    m.__class__ = FP4Linear  # sin construir capas nuevas: no consume azar
                    m.fp4, m.hadamard = flags, cfg.hadamard
