"""Optimizador de flips del experimento 003."""
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from cervanteslabs.config import load_config
from cervanteslabs.models import build_model
from cervanteslabs.quant import BitLinear, set_lambda
from cervanteslabs.registry import resolve

E = Path(__file__).resolve().parents[1]
SMALL = {"d_model": 32, "n_layers": 2, "n_heads": 4, "d_ff": 64, "max_len": 32}


def build(kind):
    torch.manual_seed(0)
    model, _ = build_model({**SMALL, "kind": kind}, 100)
    set_lambda(model, 1.0)
    return model


def test_arranca_igual_que_el_ste():
    ids = torch.randint(100, (2, 16))
    with torch.no_grad():
        torch.testing.assert_close(build(f"{E}/piezas/modelo.py:FlipLM")(ids), build("tinylm")(ids))


def test_ste_con_escala_aprendida_arranca_igual_y_aprende_la_escala():
    ids = torch.randint(100, (2, 16))
    ste, escala = build("tinylm"), build(f"{E}/piezas/modelo.py:EscalaLM")
    for m in (ste, escala):
        F.cross_entropy(m(ids).flatten(0, 1), ids.flatten()).backward()
    torch.testing.assert_close(escala(ids), ste(ids))
    capas = [[m for m in x.modules() if isinstance(m, BitLinear)] for x in (ste, escala)]
    for a, b in zip(*capas):
        torch.testing.assert_close(b.weight.grad, a.weight.grad)  # mismo gradiente al latente
        assert b.log_scale.grad.abs() > 0


def test_los_trits_son_validos_sin_saltos_dobles_y_el_acumulador_es_int8():
    model = build(f"{E}/piezas/modelo.py:FlipLM")
    cfg = load_config(E / "configs/25m.yaml")
    opt = resolve(f"{E}/piezas/optim.py:flip", {}, "opt")(model, cfg, "cpu", flip_frac=0.2, gain=60.0, threshold=1)
    layers = [m for m in model.modules() if isinstance(m, BitLinear)]
    prev = [m.weight.detach().clone() for m in layers]
    total = 0
    for _ in range(30):
        ids = torch.randint(100, (4, 16))
        opt.zero_grad()
        F.cross_entropy(model(ids).flatten(0, 1), ids.flatten()).backward()
        opt.step()
        for i, m in enumerate(layers):
            now = m.weight.detach()
            assert set(now.unique().tolist()) <= {-1.0, 0.0, 1.0}
            assert (now - prev[i]).abs().max() <= 1
            total += int((now != prev[i]).sum())
            prev[i] = now.clone()
        assert all(a.dtype == torch.int8 and int(a.min()) >= -127 for a in opt.acc)
    assert total > 0


def test_factorizado_iguala_filas_y_columnas_de_distinta_escala():
    model = build(f"{E}/piezas/modelo.py:FlipLM")
    opt = resolve(f"{E}/piezas/optim.py:flip_factorizado", {}, "opt")(model, load_config(E / "configs/25m.yaml"), "cpu")
    filas, columnas = opt.trits[0].shape
    g = torch.logspace(-3, 1, filas)[:, None] * torch.logspace(-2, 0, columnas)[None, :]
    torch.testing.assert_close(opt.empuje(0, g), torch.full_like(g, opt.gain))


@pytest.mark.parametrize("optimizador", ["flip", "flip_factorizado"])
def test_guardar_y_reanudar_da_lo_mismo_que_no_parar(optimizador):
    cfg = load_config(E / "configs/25m.yaml")

    def nuevo():
        model = build(f"{E}/piezas/modelo.py:FlipLM")
        fabrica = resolve(f"{E}/piezas/optim.py:{optimizador}", {}, "opt")
        return model, fabrica(model, cfg, "cpu", flip_frac=0.05, threshold=1)

    def pasos(model, opt, desde, hasta):
        for step in range(desde, hasta):
            torch.manual_seed(step)
            ids = torch.randint(100, (4, 16))
            opt.zero_grad()
            F.cross_entropy(model(ids).flatten(0, 1), ids.flatten()).backward()
            opt.step()

    seguido = nuevo()
    pasos(*seguido, 0, 8)
    model, opt = nuevo()
    pasos(model, opt, 0, 4)
    estado_modelo = {k: v.clone() for k, v in model.state_dict().items()}
    estado_opt = opt.state_dict()
    cortado = nuevo()
    cortado[0].load_state_dict(estado_modelo)
    cortado[1].load_state_dict(estado_opt)
    pasos(*cortado, 4, 8)

    for k, v in seguido[0].state_dict().items():
        assert torch.equal(v, cortado[0].state_dict()[k]), k
    assert all(torch.equal(a, b) for a, b in zip(seguido[1].acc, cortado[1].acc))
    assert seguido[1].stats() == cortado[1].stats()
