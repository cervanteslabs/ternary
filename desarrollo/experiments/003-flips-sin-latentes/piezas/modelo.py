"""TinyLM sin pesos latentes: cada matriz guarda trits {-1,0,1} y una escala aprendida.

Arranca igual que el ternario STE con la misma semilla: trits = ternarizar la inicialización
y escala = media de sus valores absolutos.

Ojo: en este piloto los trits se guardan en un tensor FP32 (autograd lo exige así). La
memoria de 2 bits por peso es teórica, no medida.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from cervanteslabs.models import TinyLM
from cervanteslabs.quant import BitLinear, quantize_activation, ternarize_weight


class FlipLinear(BitLinear):
    def ternarize(self):
        return self.weight.detach(), self.log_scale.exp()

    def forward(self, x):
        x = x + (quantize_activation(x, self.bits_activacion) - x).detach().to(x.dtype)
        return F.linear(x, self.weight * self.log_scale.exp())


class FlipLM(TinyLM):
    def __init__(self, cfg):
        super().__init__(cfg)
        for m in list(self.modules()):
            if type(m) is BitLinear:
                trits, scale = ternarize_weight(m.weight.detach())
                m.__class__ = FlipLinear  # sin construir capas nuevas: no consume azar
                m.weight.data.copy_(trits)
                m.log_scale = nn.Parameter(torch.log(scale))


class EscalaLinear(BitLinear):
    """STE con latentes, como `BitLinear`, pero con la escala aprendida como en `FlipLinear`."""

    def ternarize(self):
        return ternarize_weight(self.weight, self.escala, self.umbral)[0], self.log_scale.exp()

    def forward(self, x):
        trits, scale = self.ternarize()
        w = trits.detach() * scale + (self.weight - self.weight.detach())  # el gradiente pasa al latente
        x = x + (quantize_activation(x, self.bits_activacion) - x).detach().to(x.dtype)
        return F.linear(x, w)


class EscalaLM(TinyLM):
    """Ablación de B: separa el efecto de aprender la escala del de quitar los latentes."""

    def __init__(self, cfg):
        super().__init__(cfg)
        for m in list(self.modules()):
            if type(m) is BitLinear:
                scale = ternarize_weight(m.weight.detach())[1]
                m.__class__ = EscalaLinear
                m.log_scale = nn.Parameter(torch.log(scale))
