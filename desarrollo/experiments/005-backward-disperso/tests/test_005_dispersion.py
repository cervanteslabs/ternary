"""Backward disperso del experimento 005."""
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from cervanteslabs.config import load_config
from cervanteslabs.models import build_model
from cervanteslabs.quant import BitLinear, set_lambda
from cervanteslabs.registry import resolve
from cervanteslabs.train.optimizers import OPTIMIZERS

E = Path(__file__).resolve().parents[1]
KIND = f"{E}/piezas/modelo.py:SparseLM"
SMALL = {"d_model": 32, "n_layers": 2, "n_heads": 4, "d_ff": 64, "max_len": 32}
DISPERSAS = ["topk_token", "topk_unified", "random"]


def build(lam=1.0, **extra):
    torch.manual_seed(0)
    model, _ = build_model({**SMALL, **extra}, 100)
    set_lambda(model, lam)
    return model


def grads(model):
    torch.manual_seed(1)
    ids = torch.randint(100, (4, 16))
    logits = model(ids)
    F.cross_entropy(logits.flatten(0, 1), ids.flatten()).backward()
    return logits.detach(), {n: p.grad for n, p in model.named_parameters()}


def test_las_configs_son_de_este_experimento():
    for config in E.glob("configs/*.yaml"):
        assert load_config(config).experiment == E.name


@pytest.mark.parametrize("lam", [0.0, 1.0], ids=["fp", "ternario"])
@pytest.mark.parametrize("target", ["weight", "input", "both"])
@pytest.mark.parametrize("s", DISPERSAS)
def test_con_r_1_es_el_denso_de_autograd(s, target, lam):
    y0, g0 = grads(build(lam))
    y1, g1 = grads(build(lam, kind=KIND, s=s, r=1.0, target=target))
    torch.testing.assert_close(y1, y0)
    for n in g0:
        torch.testing.assert_close(g1[n], g0[n])


@pytest.mark.parametrize("s", DISPERSAS)
def test_el_forward_no_cambia(s):
    assert torch.equal(grads(build())[0], grads(build(kind=KIND, s=s, r=0.1))[0])


@pytest.mark.parametrize("s", ["topk_token", "topk_unified"])
@pytest.mark.parametrize("target", ["weight", "input", "both"])
def test_la_seleccion_en_una_capa(s, target):
    """Contra la definición: S(G).T @ x para los pesos y G o S(G) @ w para la entrada."""
    modelo = resolve(KIND, {}, "m").__init__.__globals__
    torch.manual_seed(0)
    x, w, g = torch.randn(6, 5, requires_grad=True), torch.randn(8, 5, requires_grad=True), torch.randn(6, 8)
    modelo["_Lineal"].apply(x, w, s, 0.25, target).backward(g)
    mask = torch.zeros_like(g)
    if s == "topk_token":
        mask.scatter_(1, g.abs().topk(2, dim=1).indices, 1.0)
    else:
        mask[:, g.abs().sum(0).topk(2).indices] = 1.0
    torch.testing.assert_close(w.grad, (g * mask if target != "input" else g).T @ x.detach())
    torch.testing.assert_close(x.grad, (g * mask if target != "weight" else g) @ w.detach())


def test_el_optimizador_mide_cobertura_y_no_cambia_el_adamw():
    cfg = load_config(E / "configs/25m.yaml")
    modelos = build(kind=KIND, s="topk_unified", r=0.25), build(kind=KIND, s="topk_unified", r=0.25)
    medido = resolve(cfg.train.optimizer, {}, "opt")(modelos[0], cfg, "cpu")
    normal = OPTIMIZERS["adamw"](modelos[1], cfg, "cpu")
    for modelo, opt in zip(modelos, (medido, normal)):
        grads(modelo)
    norma = torch.stack([p.grad.norm() for p in modelos[0].parameters()]).norm().item()
    for opt in (medido, normal):
        opt.step()
    for a, b in zip(modelos[0].parameters(), modelos[1].parameters()):
        assert torch.equal(a, b)
    capas = {n.rsplit(".", 1)[-1] for n, m in modelos[0].named_modules() if isinstance(m, BitLinear)}
    assert set(medido.stats()["cobertura"]) == capas
    assert medido.stats()["cobertura"]["q"] == 0.25  # 8 filas de 32
    assert medido.stats()["norma_grad"] == pytest.approx(norma, abs=1e-3)
