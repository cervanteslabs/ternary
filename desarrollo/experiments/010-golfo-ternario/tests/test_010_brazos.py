"""Los brazos del 010, con un modelo diminuto."""
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

E = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(E / "piezas")]
import brazos  # noqa: E402

M = {"layers": 2, "width": 32, "heads": 4, "mlp": 64}
V, C = 100, 16


def crear(brazo):
    torch.manual_seed(0)
    return brazos.construir(brazo, M, V, C).eval()


def ids():
    return torch.randint(0, V, (2, C), generator=torch.Generator().manual_seed(1))


def test_T_parte_de_los_mismos_pesos_que_D():
    d, t = crear("D").state_dict(), crear("T").state_dict()
    assert d.keys() == t.keys() and all(torch.equal(d[k], t[k]) for k in d)


def test_T_es_D_con_las_matrices_de_los_bloques_ternarias():
    d, t = crear("D"), crear("T")
    sd = brazos.pesos_finales(t)
    for nombre, p in sd.items():
        if nombre.startswith("blocks.") and nombre.endswith("weight") and p.dim() == 2:
            assert len(p.unique()) <= 3, nombre
    d.load_state_dict(sd)
    assert torch.allclose(d(ids()), t(ids()), atol=1e-6)
    assert sum(isinstance(m, brazos.Ternario) for m in t.modules()) == 4 * M["layers"]


def test_neox_ida_y_vuelta():
    sd = brazos.pesos_finales(crear("D"))
    vuelta = brazos.desde_neox(brazos.a_neox(sd, M), M)
    assert sd.keys() == vuelta.keys() and all(torch.equal(sd[k], vuelta[k]) for k in sd)


def test_B_es_nuestro_tinylm():
    b = crear("B")
    assert type(b).__name__ == "TinyLM" and not any(isinstance(m, nn.Linear) and m.bias is not None for m in b.modules())
    assert b(ids()).shape == (2, C, V)


@pytest.mark.parametrize("brazo", ["D", "T"])
def test_exportado_a_hugging_face_da_lo_mismo(brazo, tmp_path):
    transformers = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models

    tok = tmp_path / "tokenizer.json"
    Tokenizer(models.WordLevel({"<bos>": 0, "<eos>": 1}, unk_token="<eos>")).save(str(tok))
    net = crear(brazo)
    brazos.guardar_hf(net, tmp_path / "ck", tok, M, V, C)
    hf = transformers.GPTNeoXForCausalLM.from_pretrained(tmp_path / "ck", dtype=torch.float32).eval()
    with torch.no_grad():
        assert torch.allclose(hf(ids()).logits, net(ids()), atol=1e-4)
