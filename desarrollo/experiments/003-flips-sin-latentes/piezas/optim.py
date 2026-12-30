"""Flips con acumulador int8 para los trits; AdamW para todo lo demás.

Por matriz y paso:
  v = -grad / rms(grad)
  acc <- redondeo_estocástico(acc * (1 - fuga) + ganancia * v), recortado a [-127, 127]
  cambian un nivel, como mucho, los `frac` pesos con mayor |acc| (y |acc| >= umbral) que
  puedan moverse en ese sentido; su acumulador vuelve a 0.
`frac` = flip_frac * lr_actual / train.lr, así que sigue el mismo schedule que el lr.
"""
import torch

from cervanteslabs.quant import BitLinear


class FlipStats:
    """Fracción de cada estado, cambios netos desde el registro anterior y ceros que nunca se movieron."""

    def __init__(self, weights, ternarize):
        self.weights, self.ternarize = weights, ternarize
        self.prev = [t.to(torch.int8) for t in self._trits()]
        self.moved = [torch.zeros_like(t, dtype=torch.bool) for t in self.prev]

    def _trits(self):
        with torch.no_grad():
            return [self.ternarize(w) for w in self.weights]

    def __call__(self) -> dict:
        now = [t.to(torch.int8) for t in self._trits()]
        n = sum(t.numel() for t in now)
        changed = 0
        for i, (a, b) in enumerate(zip(now, self.prev)):
            diff = a != b
            changed += int(diff.sum())
            self.moved[i] |= diff
        self.prev = now
        out = {name: round(sum(int((t == v).sum()) for t in now) / n, 4)
               for name, v in (("neg", -1), ("cero", 0), ("pos", 1))}
        out["cambio_neto"] = changed / n
        out["ceros_nunca_movidos"] = round(
            sum(int(((t == 0) & ~m).sum()) for t, m in zip(now, self.moved)) / n, 4)
        if torch.cuda.is_available():
            out["pico_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        return out


class Flip:
    def __init__(self, model, cfg, device, flip_frac=1e-3, gain=6.0, leak=1 / 64, threshold=32):
        tc = cfg.train
        self.trits = [m.weight for m in model.modules() if isinstance(m, BitLinear)]
        ids = {id(w) for w in self.trits}
        rest = [p for p in model.parameters() if id(p) not in ids]
        self.adamw = torch.optim.AdamW(
            [{"params": [p for p in rest if p.dim() >= 2], "weight_decay": tc.weight_decay},
             {"params": [p for p in rest if p.dim() < 2], "weight_decay": 0.0}],
            lr=tc.lr, betas=tuple(tc.betas), fused=device == "cuda")
        # Grupo aparte (sin parámetros de AdamW) solo para recibir el lr del schedule.
        self.group = {"params": self.trits, "lr": tc.lr, "weight_decay": 0.0}
        self.param_groups = [*self.adamw.param_groups, self.group]
        self.peak, self.flip_frac = tc.lr, flip_frac
        self.gain, self.leak, self.threshold = gain, leak, threshold
        self.acc = [torch.zeros_like(w, dtype=torch.int8) for w in self.trits]
        self.flips = torch.zeros((), dtype=torch.long, device=self.trits[0].device)
        self.steps = 0
        self._stats = FlipStats(self.trits, lambda w: w)

    def zero_grad(self, set_to_none=True):
        for p in (p for g in self.param_groups for p in g["params"]):
            p.grad = None

    @torch.no_grad()
    def step(self):
        self.adamw.step()
        frac = self.flip_frac * self.group["lr"] / self.peak
        for i, (w, acc) in enumerate(zip(self.trits, self.acc)):
            new = acc.float() * (1 - self.leak) - self.empuje(i, w.grad.float())
            new = (new + torch.rand_like(new)).floor_().clamp_(-127, 127)
            flat, wf = new.view(-1), w.view(-1)
            can = ((flat > 0) & (wf < 1)) | ((flat < 0) & (wf > -1))
            score = torch.where(can & (flat.abs() >= self.threshold), flat.abs() + torch.rand_like(flat), 0.0)
            k = int(frac * flat.numel() + torch.rand(()).item())
            if k:
                top, idx = score.topk(k)
                idx = idx[top > 0]
                wf[idx] += flat[idx].sign()
                flat[idx] = 0
                self.flips += idx.numel()
            acc.copy_(new)
        self.steps += 1

    def empuje(self, i, g):
        """Lo que se resta al acumulador de la matriz `i`: el gradiente con rms = gain."""
        return self.gain * g / g.square().mean().sqrt().clamp(min=1e-20)

    def stats(self) -> dict:
        out = self._stats()
        out["flips_por_paso"] = int(self.flips) / max(self.steps, 1) / sum(w.numel() for w in self.trits)
        self.flips.zero_()
        self.steps = 0
        return out

    def state_dict(self):
        return {"adamw": self.adamw.state_dict(), "acc": self.acc, "moved": self._stats.moved,
                "prev": self._stats.prev, "flips": self.flips, "steps": self.steps}

    def load_state_dict(self, state):
        self.adamw.load_state_dict(state["adamw"])
        self.param_groups = [*self.adamw.param_groups, self.group]
        for name, dst in (("acc", self.acc), ("moved", self._stats.moved), ("prev", self._stats.prev)):
            for d, s in zip(dst, state[name]):
                d.copy_(s)
        self.flips.copy_(state["flips"])
        self.steps = state["steps"]


class FlipFactorizado(Flip):
    """C2: el segundo momento de cada peso se estima como fila[i] * columna[j] / total.

    Las tres son medias móviles de g² (idea de Adafactor), así que cuestan un número por
    fila y por columna. El resultado se reescala a rms = gain, como en `Flip`.
    """

    def __init__(self, model, cfg, device, beta=0.99, **args):
        super().__init__(model, cfg, device, **args)
        self.beta = beta
        self.filas = [torch.zeros(w.shape[0], device=w.device) for w in self.trits]
        self.columnas = [torch.zeros(w.shape[1], device=w.device) for w in self.trits]
        self.totales = [torch.zeros((), device=w.device) for w in self.trits]
        self.vistos = [0] * len(self.trits)

    def empuje(self, i, g):
        g2 = g.square()
        f, c, t = self.filas[i], self.columnas[i], self.totales[i]
        for media, nueva in ((f, g2.mean(1)), (c, g2.mean(0)), (t, g2.mean())):
            media.lerp_(nueva, 1 - self.beta)
        self.vistos[i] += 1
        sesgo = 1 - self.beta ** self.vistos[i]  # las medias empiezan en cero, como en Adam
        f, c, t = ((x / sesgo).clamp(min=1e-30).sqrt() for x in (f, c, t))
        v = g / (f[:, None] * (c[None, :] / t))
        return self.gain * v / v.square().mean().sqrt().clamp(min=1e-20)

    def state_dict(self):
        return {**super().state_dict(), "filas": self.filas, "columnas": self.columnas,
                "totales": self.totales, "vistos": self.vistos}

    def load_state_dict(self, state):
        super().load_state_dict(state)
        for name in ("filas", "columnas", "totales"):
            for d, o in zip(getattr(self, name), state[name]):
                d.copy_(o)
        self.vistos = list(state["vistos"])


class AdamWStats(torch.optim.AdamW):
    """El AdamW de siempre, registrando los estados ternarios de los pesos latentes (brazos A y B)."""

    def stats(self) -> dict:
        return self._stats()


def flip(model, cfg, device, **args):
    return Flip(model, cfg, device, **args)


def flip_factorizado(model, cfg, device, **args):
    return FlipFactorizado(model, cfg, device, **args)


def adamw_stats(model, cfg, device):
    tc = cfg.train
    opt = AdamWStats(
        [{"params": [p for p in model.parameters() if p.dim() >= 2], "weight_decay": tc.weight_decay},
         {"params": [p for p in model.parameters() if p.dim() < 2], "weight_decay": 0.0}],
        lr=tc.lr, betas=tuple(tc.betas), fused=device == "cuda")
    layers = [m for m in model.modules() if isinstance(m, BitLinear)]
    opt._stats = FlipStats([m.weight for m in layers], lambda w: w.sign() * (w.abs() > 0.5 * w.abs().mean()))
    return opt
