"""Tests del FP4 simulado."""
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from cervanteslabs.models import build_model
from cervanteslabs.quant import BitLinear, ternarize_weight
from cervanteslabs.registry import load_file

E = Path(__file__).resolve().parents[1]
modelo = load_file(E / "piezas" / "modelo.py")
q = modelo.q

SMALL = {"d_model": 32, "n_layers": 2, "n_heads": 4, "d_ff": 64, "max_len": 16}


def construir(**extra):
    torch.manual_seed(0)
    return build_model({**SMALL, "kind": f"{E}/piezas/modelo.py:FP4LM", **extra}, 100)[0]


def paso(model, lam=1.0):
    for m in model.modules():
        if isinstance(m, BitLinear):
            m.lam = lam
    torch.manual_seed(1)
    ids = torch.randint(0, 100, (2, 16))
    loss = F.cross_entropy(model(ids).flatten(0, 1), ids.roll(-1, 1).flatten())
    loss.backward()
    return loss.detach(), [p.grad.clone() for p in model.parameters()]


def test_los_valores_son_de_e2m1_con_una_escala_por_bloque():
    torch.manual_seed(0)
    x = torch.randn(8, 64) * torch.logspace(-3, 1, 64)
    for estocastico in (False, True):
        bloques = q.fp4(x, estocastico).reshape(-1, 16)
        for bloque, original in zip(bloques, x.reshape(-1, 16)):
            escala = q._escalas(original.abs().max(), x.abs().max())
            v = bloque.abs() / escala
            assert (v[:, None] - torch.tensor(q.NIVELES)).abs().amin(1).max() < 1e-5


def test_un_peso_ternario_no_pierde_nada_en_fp4():
    torch.manual_seed(0)
    trits, escala = ternarize_weight(torch.randn(48, 80))
    w = trits * escala
    for cuantizado in (q.fp4(w), q.fp4_2d(w)):
        torch.testing.assert_close(cuantizado, w)


def test_el_redondeo_estocastico_es_insesgado():
    torch.manual_seed(0)
    x = torch.randn(1, 32)
    media = sum(q.fp4(x, estocastico=True) for _ in range(4000)) / 4000
    # La escala E4M3 se redondea al más cercano (como en NVFP4) y puede recortar un poco el máximo del bloque.
    bloques = x.reshape(2, 16)
    tope = 6 * q._escalas(bloques.abs().amax(1, keepdim=True), x.abs().max())
    torch.testing.assert_close(media, bloques.clamp(-tope, tope).reshape(1, 32), atol=0.03, rtol=0.0)


def test_hadamard_conserva_los_productos():
    torch.manual_seed(0)
    a, b = torch.randn(3, 40), torch.randn(5, 40)  # 40 no es múltiplo de 16: rellena
    torch.testing.assert_close(q.hadamard(a) @ q.hadamard(b).T, a @ b.T)


def test_sin_cuantizar_los_gradientes_son_los_de_autograd(monkeypatch):
    for nombre in ("fp4", "fp4_2d"):
        monkeypatch.setattr(q, nombre, lambda x, estocastico=False: x)
    torch.manual_seed(0)
    x, w, g = torch.randn(2, 16, 32), torch.randn(48, 32), torch.randn(2, 16, 48)
    a, b = [x.clone().requires_grad_(), w.clone().requires_grad_()], [x.clone().requires_grad_(), w.clone().requires_grad_()]
    F.linear(*a).backward(g)
    modelo._Lineal.apply(*b, False, 8, "few", True).backward(g)
    for esperado, obtenido in zip(a, b):
        torch.testing.assert_close(obtenido.grad, esperado.grad)


def test_apagado_es_el_modelo_de_siempre_bit_a_bit():
    torch.manual_seed(0)
    base = build_model(SMALL, 100)[0]
    (loss_a, grads_a), (loss_b, grads_b) = paso(base), paso(construir())
    assert torch.equal(loss_a, loss_b)
    assert all(torch.equal(a, b) for a, b in zip(grads_a, grads_b))


def test_el_ultimo_bloque_se_queda_como_siempre():
    model = construir(fp4="few")
    assert [b.ff.up.fp4 for b in model.blocks] == ["few", ""]


@pytest.mark.parametrize("flags", ["f", "fe", "few"])
@pytest.mark.parametrize("lam", [0.0, 1.0])
def test_cada_brazo_da_perdida_y_gradientes_finitos(flags, lam):
    loss, grads = paso(construir(fp4=flags), lam)
    assert loss.isfinite() and all(g.isfinite().all() for g in grads)
    assert not torch.equal(loss, paso(construir(), lam)[0])


def test_compilado_da_la_misma_perdida():
    compilado = construir(fp4="few")
    compilado.compile()
    torch.testing.assert_close(paso(compilado)[0], paso(construir(fp4="few"))[0])


@pytest.mark.parametrize("extra", [{"fp4": "x"}, {"bf16_bloques": 3}])
def test_una_configuracion_imposible_falla(extra):
    with pytest.raises(ValueError):
        construir(**extra)
