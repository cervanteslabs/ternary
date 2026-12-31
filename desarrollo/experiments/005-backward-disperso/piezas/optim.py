"""El AdamW de siempre, midiendo por tipo de capa (q, k, v, o, up, down) en los pasos que se registran:

cobertura  fracción de filas de W con gradiente no nulo
cambio     fracción de pesos ternarios que cambian de estado en ese paso
cero       fracción de pesos ternarios a 0

Además, la norma global del gradiente antes del recorte (norma_grad, en el paso registrado) y la
fracción de pasos recortados desde el registro anterior (recortados).
"""
import torch

from cervanteslabs.quant import BitLinear


class MedidaAdamW(torch.optim.AdamW):
    @torch.no_grad()
    def step(self, closure=None):
        norma = self.suma.sqrt().item()
        self.suma.zero_()
        self.vistos += 1
        self.cortados += norma > self.clip
        estado = self.state.get(self.capas[0][1].weight)
        paso = int(estado["step"]) if estado else 0  # sobrevive a reanudar
        if paso % self.cada and paso != self.total - 1:
            return super().step(closure)
        antes = [m.ternarize()[0].to(torch.int8) for _, m in self.capas]
        filas = [(m.weight.grad != 0).any(1).float().mean().item() for _, m in self.capas]
        perdida = super().step(closure)
        grupos = {}
        for (tipo, m), a, fila in zip(self.capas, antes, filas):
            t = m.ternarize()[0].to(torch.int8)
            grupos.setdefault(tipo, []).append((fila, (t != a).float().mean().item(), (t == 0).float().mean().item()))
        self.medida = {nombre: {tipo: round(sum(v[i] for v in vs) / len(vs), 6) for tipo, vs in grupos.items()}
                       for i, nombre in enumerate(("cobertura", "cambio", "cero"))}
        self.medida.update(norma_grad=round(norma, 4), recortados=round(self.cortados / self.vistos, 4))
        self.cortados = self.vistos = 0
        return perdida

    def stats(self) -> dict:
        return self.medida


def adamw(model, cfg, device):
    tc = cfg.train
    decay = [p for p in model.parameters() if p.dim() >= 2]
    other = [p for p in model.parameters() if p.dim() < 2]
    opt = MedidaAdamW(
        [{"params": decay, "weight_decay": tc.weight_decay}, {"params": other, "weight_decay": 0.0}],
        lr=tc.lr, betas=tuple(tc.betas), fused=device == "cuda")
    opt.capas = [(n.rsplit(".", 1)[-1], m) for n, m in model.named_modules() if isinstance(m, BitLinear)]
    opt.cada, opt.total, opt.medida = tc.log_every, tc.steps, {}
    opt.clip, opt.cortados, opt.vistos = tc.grad_clip, 0, 0
    opt.suma = torch.zeros((), device=device)

    def sumar(p):  # se llama durante el backward, antes del recorte
        opt.suma += p.grad.float().square().sum()

    for p in model.parameters():
        p.register_post_accumulate_grad_hook(sumar)
    return opt
