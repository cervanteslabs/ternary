"""Transformer pequeño tipo Llama con las piezas de BitNet (SubLN y ReLU²).

El mismo código sirve para el modelo ternario y su gemelo FP: solo cambia
`lam` en las BitLinear. Así la comparación es justa.
"""
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..quant import BitLinear


@dataclass
class ModelConfig:
    vocab_size: int = 4000
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    d_ff: int = 1024
    max_len: int = 192
    rope_theta: float = 10000.0


def apply_rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        d = cfg.d_model
        self.q, self.k, self.v = BitLinear(d, d), BitLinear(d, d), BitLinear(d, d)
        self.sub_norm = nn.RMSNorm(d)
        self.o = BitLinear(d, d)

    def forward(self, x, cos, sin):
        B, T, D = x.shape
        q, k, v = (f(x).view(B, T, self.n_heads, -1).transpose(1, 2) for f in (self.q, self.k, self.v))
        q, k = apply_rope(q.float(), cos, sin), apply_rope(k.float(), cos, sin)
        y = F.scaled_dot_product_attention(q, k, v.float(), is_causal=True)
        return self.o(self.sub_norm(y.transpose(1, 2).reshape(B, T, D)))


class FeedForward(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.up = BitLinear(cfg.d_model, cfg.d_ff)
        self.sub_norm = nn.RMSNorm(cfg.d_ff)
        self.down = BitLinear(cfg.d_ff, cfg.d_model)

    def forward(self, x):
        return self.down(self.sub_norm(F.relu(self.up(x)).square()))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.norm1, self.attn = nn.RMSNorm(cfg.d_model), Attention(cfg)
        self.norm2, self.ff = nn.RMSNorm(cfg.d_model), FeedForward(cfg)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.ff(self.norm2(x))


class TinyLM(nn.Module):
    Config = ModelConfig  # las variantes declaran aquí sus mandos propios

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.d_model)  # nunca se ternariza
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = nn.RMSNorm(cfg.d_model)
        self.apply(self._init)

        head_dim = cfg.d_model // cfg.n_heads
        freqs = 1.0 / cfg.rope_theta ** (torch.arange(0, head_dim, 2).float() / head_dim)
        angles = torch.outer(torch.arange(cfg.max_len).float(), freqs)
        self.register_buffer("cos", angles.cos(), persistent=False)
        self.register_buffer("sin", angles.sin(), persistent=False)

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, ids):
        T = ids.size(1)
        x = self.run_blocks(self.embed(ids), self.cos[:T], self.sin[:T])
        return F.linear(self.norm(x), self.embed.weight)  # cabeza atada al embedding

    def run_blocks(self, x, cos, sin):
        for block in self.blocks:
            x = block(x, cos, sin)
        return x
