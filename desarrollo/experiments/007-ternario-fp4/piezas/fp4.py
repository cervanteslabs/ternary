"""NVFP4 simulado: cuantiza y descuantiza. Los productos siguen en la precisión de siempre.

Cada bloque de 16 (o de 16x16) comparte una escala E4M3, y cada tensor una escala FP32, como en
https://arxiv.org/abs/2509.25149. Los elementos son E2M1: 0, 0.5, 1, 1.5, 2, 3, 4, 6 y sus negativos.
"""
import torch
import torch.nn.functional as F

BLOQUE = 16
NIVELES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _escalas(amax, total):
    """Escala de cada bloque a partir de su máximo y del máximo del tensor."""
    de_tensor = (total / (6.0 * 448.0)).clamp(min=1e-30)
    de_bloque = (amax / 6.0 / de_tensor).to(torch.float8_e4m3fn).float().clamp(min=2.0**-9)
    return de_bloque * de_tensor


def _redondear(x, escala, estocastico):
    niveles = x.new_tensor(NIVELES)
    v = (x.abs() / escala).clamp(max=6.0)
    if estocastico:  # sube de nivel con probabilidad proporcional a la distancia: insesgado
        arriba = torch.bucketize(v, niveles).clamp(max=len(NIVELES) - 1)
        abajo = (arriba - 1).clamp(min=0)
        lo, hi = niveles[abajo], niveles[arriba]
        q = torch.where(torch.rand_like(v) < (v - lo) / (hi - lo).clamp(min=0.5), hi, lo)
    else:
        q = niveles[torch.bucketize(v, (niveles[1:] + niveles[:-1]) / 2)]
    return x.sign() * q * escala


def _rellenar(n):
    return -n % BLOQUE


def fp4(x, estocastico=False):
    """Bloques de 16 a lo largo de la última dimensión."""
    x = x.float()
    n = x.shape[-1]
    b = F.pad(x, (0, _rellenar(n))).unflatten(-1, (-1, BLOQUE))
    a = b.abs()
    escala = _escalas(a.amax(-1, keepdim=True), a.amax())
    return _redondear(b, escala, estocastico).flatten(-2)[..., :n]


def fp4_2d(w):
    """Bloques de 16x16 de una matriz: la misma cuantización sirve traspuesta."""
    w = w.float()
    o, i = w.shape
    b = F.pad(w, (0, _rellenar(i), 0, _rellenar(o)))
    b = b.unflatten(0, (-1, BLOQUE)).unflatten(2, (-1, BLOQUE))
    a = b.abs()
    escala = _escalas(a.amax((1, 3), keepdim=True), a.amax())
    return _redondear(b, escala, False).flatten(2, 3).flatten(0, 1)[:o, :i]


def hadamard(x):
    """Hadamard ortonormal de 16 por bloques de la última dimensión, rellenando con ceros.

    Conserva los productos escalares: hadamard(a) · hadamard(b) = a · b.
    """
    x = x.float()
    h = x.new_tensor([[1.0, 1.0], [1.0, -1.0]])
    h16 = torch.kron(torch.kron(h, h), torch.kron(h, h)) / 4.0
    return (F.pad(x, (0, _rellenar(x.shape[-1]))).unflatten(-1, (-1, BLOQUE)) @ h16).flatten(-2)
