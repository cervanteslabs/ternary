"""Cuantización ternaria al estilo BitNet b1.58.

Idea clave (QAT + STE): el optimizador actualiza unos pesos "maestros" en FP32,
pero el forward usa su versión ternaria. El truco `x + (q(x) - x).detach()` hace
que el valor sea q(x) y el gradiente pase como si q fuera la identidad (STE).
"""
import torch


def ternarize_weight(w: torch.Tensor, escala: str = "media", umbral: float = 0.5):
    """Devuelve (trits en {-1,0,1}, escala). Una escala por tensor."""
    a = w.abs()
    if escala == "media":
        scale = a.mean()
    elif escala == "mediana":
        scale = a.median()
    else:
        raise ValueError(f"escala desconocida: {escala}")
    scale = scale.clamp(min=1e-5)
    return w.sign() * (a > umbral * scale), scale


def quantize_activation(x: torch.Tensor, bits: int = 8) -> torch.Tensor:
    """Entero con signo, escala absmax por token (cuantiza y des-cuantiza)."""
    x = x.float()
    top = 2 ** (bits - 1) - 1
    scale = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-5) / top
    return (x / scale).round().clamp(-top - 1, top) * scale
