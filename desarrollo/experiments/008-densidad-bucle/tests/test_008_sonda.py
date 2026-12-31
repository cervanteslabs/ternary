"""La sonda: datos deterministas, fichas bien formadas y bits medidos bien."""
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from cervanteslabs.config import load_config
from cervanteslabs.models import build_model
from cervanteslabs.registry import load_file
from cervanteslabs.tokenizer import Tokenizer

E = Path(__file__).resolve().parents[1]
prep = load_file(E / "scripts/prepare_data.py")
Task = load_file(E / "task.py").Task
MAX_BITS = math.log2(28 * 12 * 100 * 200 * 300 * 100 * 256)


@pytest.fixture(scope="module")
def task(tmp_path_factory):
    d = prep.preparar(tmp_path_factory.mktemp("sonda"), 300, semilla=0)
    t = Task(d, Tokenizer(d / "tokenizer.json"), 64)
    t.prepare("cpu")
    return t


def test_los_datos_son_deterministas(tmp_path):
    a = np.load(prep.preparar(tmp_path / "a", 300) / "personas.npy")
    b = np.load(prep.preparar(tmp_path / "b", 300) / "personas.npy")
    assert (a == b).all() and len({tuple(r) for r in a[:, :3]}) == 300  # nombres únicos


def test_las_fichas_llevan_los_atributos_de_cada_persona(task):
    x, y = task.sample_batch(torch.Generator().manual_seed(0), 16)
    assert x.shape == y.shape and x.shape[1] <= 64
    assert (y[:, :3] == -100).all()
    for fila in x.numpy():
        persona = np.flatnonzero((task.ids[:, :3] == fila[1:4]).all(1))
        assert len(persona) == 1
        for a in range(len(task.atributos)):
            assert task.ids[persona[0], 3 + a] in fila


def test_bits_con_un_oraculo_y_al_azar(task):
    personas = np.arange(10)
    x, pos = task.canonica(personas)
    for a, p in enumerate(pos):  # la posición predice el valor del atributo
        assert (x[:, p + 1].numpy() == task.ids[personas, 3 + a]).all()
    oraculo = torch.zeros(*x.shape, task.tok.vocab_size)
    for a, p in enumerate(pos):
        oraculo[torch.arange(10), p, torch.from_numpy(task.ids[personas, 3 + a])] = 100.0
    assert task.bits(oraculo, pos, task.correcta[personas]).sum() / 10 == pytest.approx(MAX_BITS, abs=1e-3)
    assert task.bits(torch.zeros_like(oraculo), pos, task.correcta[personas]).sum() == pytest.approx(0, abs=1e-3)


def test_el_modelo_de_la_sonda_no_entrena_el_embedding_y_puntua(task):
    cfg = load_config(E / "configs/sonda.yaml", ["model.d_model=32", "model.d_ff=64", "model.n_heads=4"])
    model, _ = build_model(cfg.model, task.tok.vocab_size)
    assert not model.embed.weight.requires_grad
    r = task.evaluate(model, None)["sonda"]
    assert r["trits"] == sum(p.numel() for n, p in model.named_parameters() if n.endswith(("q.weight", "k.weight",
                             "v.weight", "o.weight", "up.weight", "down.weight")))
    assert abs(r["bits_por_persona"]) < 5  # sin entrenar, casi nada


SMALL = {"d_model": 32, "n_layers": 2, "n_heads": 4, "d_ff": 64, "max_len": 64, "loops": 2}
M = E / "piezas/modelo.py"


def _modelo(nombre, **extra):
    model, _ = build_model({"kind": f"{M}:{nombre}", **SMALL, **extra}, 100)
    return model


def _igual_que_l(model):
    torch.manual_seed(0)
    l = _modelo("SondaLM")
    model.load_state_dict(l.state_dict())
    ids = torch.randint(100, (2, 16))
    return torch.allclose(model(ids), l(ids), atol=1e-6)


def test_las_llaves_no_guardan_nada_mas_que_l():
    l = sum(p.numel() for p in _modelo("SondaLM").parameters())
    for nombre, extra in (("SondaSigno", {}), ("SondaVentana", {"x_extra": 16})):
        m = _modelo(nombre, **extra)
        assert sum(p.numel() for p in m.parameters()) == l
        assert set(m.state_dict()) == set(_modelo("SondaLM").state_dict())
        assert not m.embed.weight.requires_grad


def test_signo_todo_positivo_es_l_y_al_azar_no():
    m = _modelo("SondaSigno")
    assert not _igual_que_l(m)
    m.signos.fill_(1.0)
    assert _igual_que_l(m)


def test_signo_sale_de_la_semilla():
    assert torch.equal(_modelo("SondaSigno").signos, _modelo("SondaSigno").signos)
    assert not torch.equal(_modelo("SondaSigno").signos, _modelo("SondaSigno", semilla_llave=1).signos)


def test_ventana_sin_desplazamiento_es_l_y_con_desplazamiento_no():
    assert _igual_que_l(_modelo("SondaVentana", x_extra=0))
    assert not _igual_que_l(_modelo("SondaVentana", x_extra=16))


def test_las_llaves_se_entrenan_un_paso():
    for nombre, extra in (("SondaSigno", {}), ("SondaVentana", {"x_extra": 16})):
        m = _modelo(nombre, **extra)
        m(torch.randint(100, (2, 16))).sum().backward()
        assert all(p.grad is not None for p in m.parameters() if p.requires_grad)


mon = load_file(M.parent / "monitor.py")


def test_los_gradientes_por_pasada_suman_el_total_en_fp():
    from cervanteslabs.quant import BitLinear, set_lambda
    m = _modelo("SondaSigno")
    set_lambda(m, 0.0)  # en fp la reconstrucción es exacta
    ids = torch.randint(100, (2, 16))
    por = mon.gradientes_por_pasada(m, ids[:, :-1], ids[:, 1:])
    capas = [c for c in m.modules() if isinstance(c, BitLinear)]
    loss = torch.nn.functional.cross_entropy(m(ids[:, :-1]).flatten(0, 1), ids[:, 1:].flatten())
    total = torch.autograd.grad(loss, [c.weight for c in capas])
    for c, g in zip(capas, total):
        assert len(por[c]) == 2 and torch.allclose(por[c][0] + por[c][1], g, atol=1e-6)
    assert set(mon.conflicto(por)) == {"cos_pasadas", "opuestos_pasadas"}


def test_el_monitor_no_toca_el_entrenamiento(task, tmp_path):
    cfg = load_config(E / "configs/sonda.yaml", [f"data_dir={task.data_dir}", f"tokenizer={task.data_dir}/tokenizer.json",
                      "model.d_model=32", "model.d_ff=64", "model.loops=2"])
    model, _ = build_model(cfg.model, task.tok.vocab_size)
    opt = mon.adamw_monitor(model, cfg, "cpu")
    x, y = task.sample_batch(torch.Generator().manual_seed(0), 8)
    torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten(), ignore_index=-100).backward()
    antes = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    pesos = {n: p.detach().clone() for n, p in model.named_parameters()}
    s = opt.stats()
    assert {"cambio_neto", "cerca_umbral", "cos_pasadas"} <= set(s)
    for n, p in model.named_parameters():
        assert torch.equal(p, pesos[n]) and (p.grad is None or torch.equal(p.grad, antes[n]))
