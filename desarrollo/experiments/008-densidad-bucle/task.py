"""Sonda de conocimiento: fichas de personas inventadas, con plantilla y orden de frases al azar.

Cada ficha: <bos> + una frase por grupo de atributos (orden al azar, plantilla al azar) + <eos>.
No se aprende el primer nombre de la ficha (no se puede predecir); todo lo demás, sí.

Puntuación: bits guardados = Σ (log₂ K − entropía cruzada en bits) sobre los atributos de cada persona,
con la softmax restringida a las K opciones del atributo, en una ficha canónica (plantilla 0, orden fijo).
"""
import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from cervanteslabs.precision import autocast
from cervanteslabs.quant import BitLinear

IGNORAR = -100
N_VAL = 512


class Task:
    def __init__(self, data_dir, tok, max_len: int):
        self.data_dir, self.tok, self.max_len = Path(data_dir), tok, max_len
        self._cargar()

    def _id(self, palabra: str) -> int:
        ids = self.tok.encode_batch([palabra])[0]
        if len(ids) != 1 or ids[0] == self.tok._tok.token_to_id("<unk>"):
            raise ValueError(f"'{palabra}' no es un token del vocabulario de la sonda")
        return ids[0]

    def _cargar(self):
        voc = json.loads((self.data_dir / "sonda.json").read_text(encoding="utf-8"))
        p = np.load(self.data_dir / "personas.npy").astype(np.int64)
        self.atributos = list(voc["atributos"])
        self.opciones = [np.array([self._id(o) for o in voc["atributos"][a]]) for a in self.atributos]
        nombres = np.array([self._id(w) for w in voc["nombres"]])
        apellidos = np.array([self._id(w) for w in voc["apellidos"]])
        # ids[i] = [nombre, apellido1, apellido2, atributo_0, ...]: tokens de la persona i
        cols = [nombres[p[:, 0]], apellidos[p[:, 1]], apellidos[p[:, 2]]]
        cols += [self.opciones[a][p[:, 3 + a]] for a in range(len(self.atributos))]
        self.ids = np.stack(cols, axis=1)
        self.correcta = p[:, 3:]  # índice de la opción correcta de cada atributo

        # Plantilla compilada: >= 0 es una columna de ids; < 0 es la palabra -(id + 1).
        self.frases = []
        for variantes in voc["plantillas"].values():
            comp = []
            for texto in variantes:
                src = []
                for w in texto.split():
                    if w == "{N}":
                        src += [0, 1, 2]
                    elif w.startswith("{"):
                        src.append(3 + self.atributos.index(w[1:-1]))
                    else:
                        src.append(-(self._id(w) + 1))
                comp.append(np.array(src))
            self.frases.append(comp)

    def describe(self) -> str:
        bits = sum(math.log2(len(o)) for o in self.opciones)
        return f"{len(self.ids)} personas, {bits:.1f} bits por persona"

    # ---- construcción de fichas
    def _frase(self, persona: int, f: int, v: int) -> np.ndarray:
        src = self.frases[f][v]
        return np.where(src >= 0, self.ids[persona][np.maximum(src, 0)], -src - 1)

    def _fichas(self, personas, variantes, ordenes):
        seqs = [np.concatenate([[self.tok.bos], *(self._frase(p, f, v[f]) for f in o), [self.tok.eos]])
                for p, v, o in zip(personas, variantes, ordenes)]
        ancho = max(len(s) for s in seqs) - 1
        if ancho > self.max_len:
            raise ValueError(f"fichas de {ancho} tokens con max_len={self.max_len}")
        ancho = min(-(-ancho // 8) * 8, self.max_len)
        x = np.full((len(seqs), ancho), self.tok.pad, dtype=np.int64)
        y = np.full((len(seqs), ancho), IGNORAR, dtype=np.int64)
        for i, s in enumerate(seqs):
            x[i, :len(s) - 1], y[i, :len(s) - 1] = s[:-1], s[1:]
        y[:, :3] = IGNORAR  # el primer nombre no se puede predecir
        return torch.from_numpy(x).to(self.device), torch.from_numpy(y).to(self.device)

    def _al_azar(self, generator, n):
        personas = torch.randint(len(self.ids), (n,), generator=generator).numpy()
        variantes = torch.randint(2, (n, len(self.frases)), generator=generator).numpy()
        ordenes = torch.rand(n, len(self.frases), generator=generator).argsort(1).numpy()
        return self._fichas(personas, variantes, ordenes)

    # ---- entrenamiento
    def prepare(self, device: str) -> None:
        self.device = device
        self.val = self._al_azar(torch.Generator().manual_seed(1234), N_VAL)

    def sample_batch(self, generator: torch.Generator, batch_size: int):
        return self._al_azar(generator, batch_size)

    def val_batch(self):
        return self.val

    # ---- evaluación
    def canonica(self, personas):
        """Fichas con plantilla 0 y orden fijo, y la posición desde la que se predice cada atributo."""
        n, nf = len(personas), len(self.frases)
        x, _ = self._fichas(personas, np.zeros((n, nf), dtype=int), np.tile(np.arange(nf), (n, 1)))
        seq = np.concatenate([[-1], *(self.frases[f][0] for f in range(nf))])  # misma forma en todas
        pos = [int(np.flatnonzero(seq == 3 + a)[0]) - 1 for a in range(len(self.atributos))]
        return x, pos

    def bits(self, logits: torch.Tensor, pos: list[int], correcta: np.ndarray) -> np.ndarray:
        """Bits guardados por atributo, sumados sobre las filas: (atributos,)."""
        out = np.zeros(len(self.atributos))
        for a, (p, ops) in enumerate(zip(pos, self.opciones)):
            lp = F.log_softmax(logits[:, p, torch.from_numpy(ops).to(logits.device)].float(), dim=-1)
            ok = lp.gather(1, torch.from_numpy(correcta[:, a]).to(logits.device)[:, None]).squeeze(1)
            out[a] = (math.log2(len(ops)) + ok / math.log(2)).sum().item()
        return out

    @torch.no_grad()
    def evaluate(self, model, run_dir, precision: str = "fp32", suffix: str = "") -> dict:
        self.device = next(model.parameters()).device.type
        model.eval()
        n = len(self.ids)
        bits, aciertos = np.zeros(len(self.atributos)), np.zeros(len(self.atributos))
        for i in range(0, n, 1024):
            personas = np.arange(i, min(i + 1024, n))
            x, pos = self.canonica(personas)
            with autocast(self.device, precision):
                logits = model(x)
            bits += self.bits(logits, pos, self.correcta[personas])
            for a, (p, ops) in enumerate(zip(pos, self.opciones)):
                pred = logits[:, p, torch.from_numpy(ops).to(logits.device)].argmax(-1).cpu().numpy()
                aciertos[a] += (pred == self.correcta[personas, a]).sum()
        trits = sum(m.weight.numel() for m in model.modules() if isinstance(m, BitLinear))
        total = float(bits.sum())
        result = {"sonda": {
            "personas": n, "bits": total, "bits_por_persona": total / n,
            "max_por_persona": sum(math.log2(len(o)) for o in self.opciones),
            "trits": trits, "bits_por_trit": total / trits,
            "atributos": {a: {"bits_por_persona": bits[k] / n, "acierto": aciertos[k] / n}
                          for k, a in enumerate(self.atributos)},
        }}
        print(result)
        return result
