"""Las garantías de la estructura: config estricta, nada se pisa, reanudar, ampliar sin editar."""
import json
from pathlib import Path

import pytest
import torch

from cervanteslabs.config import ConfigError, load_config, to_dict
from cervanteslabs.models import MODELS, TinyLM, build_model
from cervanteslabs.run import create_run_dir
from test_golden import RAIZ, ejecutar, preparar

CONFIGS = sorted(RAIZ.glob("experiments/*/configs/*.yaml"))
SMALL = {"d_model": 32, "n_layers": 2, "n_heads": 4, "d_ff": 64, "max_len": 32}


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: f"{p.parts[-3]}/{p.stem}")
def test_todas_las_configs_publicadas_cargan(path):
    cfg = load_config(path)
    build_model(cfg.model, 4000)


@pytest.mark.parametrize("override", ["train.learning_rate=1", "quant.umbrall=0.5", "trian.steps=1",
                                      "train.steps=muchos", "train.precision=fp16", "mode=binario"])
def test_una_config_mal_escrita_falla(override):
    with pytest.raises(ConfigError):
        load_config(CONFIGS[0], [override])


def test_un_mando_de_modelo_desconocido_falla():
    with pytest.raises(ConfigError):
        build_model({**SMALL, "loops": 3}, 100)  # loops no existe en tinylm


def test_la_config_resuelta_se_puede_volver_a_cargar(tmp_path):
    cfg = load_config(CONFIGS[0], ["train.lr=3e-4"], mode="fp")
    (tmp_path / "c.yaml").write_text(json.dumps(to_dict(cfg)))
    assert load_config(tmp_path / "c.yaml") == cfg


def test_con_un_loop_es_el_modelo_base_y_con_dos_no_hay_mas_parametros():
    def build(**extra):
        torch.manual_seed(0)
        return build_model({**SMALL, **extra}, 100)[0]

    ids = torch.tensor([[1, 2, 3, 4]])
    base, one, two = build(), build(kind="looped", loops=1), build(kind="looped", loops=2)
    with torch.no_grad():
        assert torch.equal(base(ids), one(ids))
        assert not torch.equal(base(ids), two(ids))
    assert sum(p.numel() for p in base.parameters()) == sum(p.numel() for p in two.parameters())


def test_un_experimento_puede_traer_su_modelo(tmp_path):
    f = tmp_path / "mio.py"
    f.write_text("from cervanteslabs.models import TinyLM\nclass Mio(TinyLM):\n    pass\n")
    model, kind = build_model({**SMALL, "kind": f"{f}:Mio"}, 100)
    assert type(model).__name__ == "Mio" and isinstance(model, TinyLM) and kind not in MODELS


def test_un_run_nunca_pisa_otro(tmp_path):
    a, b = (create_run_dir("exp", "x", root=tmp_path) for _ in range(2))
    assert a != b and b.name == "x-2"


def test_reanudar_da_lo_mismo_que_no_parar(tmp_path):
    preparar(tmp_path)
    runs = tmp_path / "runs" / "001-ordenes-json"
    args = ("config.yaml", "--mode", "transition")
    ejecutar(tmp_path, "cervanteslabs.train", *args, "--tag", "seguido")
    ejecutar(tmp_path, "cervanteslabs.train", *args, "--tag", "cortado", "--stop-after", "7")
    cut = runs / "tiny-transition-s0-cortado"
    assert (cut / "state.pt").exists() and not (cut / "ckpt.pt").exists()
    ejecutar(tmp_path, "cervanteslabs.train", "--resume", str(cut))

    def result(run: Path):
        metrics = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
        weights = torch.load(run / "ckpt.pt", weights_only=True)["model"]
        return [{k: v for k, v in m.items() if k != "s"} for m in metrics], weights

    (m1, w1), (m2, w2) = result(runs / "tiny-transition-s0-seguido"), result(cut)
    assert m1 == m2
    assert all(torch.equal(w1[k], w2[k]) for k in w1)
    assert not (cut / "state.pt").exists()
    meta = json.loads((cut / "meta.json").read_text())
    assert len(meta) == 2 and set(meta[0]["datos_sha256"]) == {"train.jsonl", "val.jsonl", "test_1_frases.jsonl"}
    assert (cut / "code.tar.gz").exists()


def test_entrenar_y_cargar_un_modelo_con_loops(tmp_path, monkeypatch):
    from cervanteslabs.checkpoint import load_run

    preparar(tmp_path)
    ejecutar(tmp_path, "cervanteslabs.train", "config.yaml", "--set", "model.kind=looped", "model.loops=2")
    monkeypatch.chdir(tmp_path)
    model, _, ck = load_run("runs/001-ordenes-json/tiny-ternary-s0", "cpu")
    assert ck["model_kind"] == "looped" and model.cfg.loops == 2


EXPERIMENTOS = sorted(RAIZ.glob("experiments/[0-9]*"))  # 000 es la plantilla
SECCIONES = ["Pregunta", "Diseño", "Predicciones y criterio", "Cómo reproducirlo", "Resultados", "Limitaciones"]


@pytest.mark.parametrize("exp", EXPERIMENTOS, ids=lambda p: p.name)
def test_cada_experimento_sigue_la_plantilla(exp):
    readme = (exp / "README.md").read_text(encoding="utf-8").splitlines()
    assert [s for s in SECCIONES if f"## {s}" not in readme] == []
    assert {p.name for p in exp.glob("*.py")} <= {"task.py"}, "el código va en piezas/, scripts/ o tests/"
    for config in exp.glob("configs/*.yaml"):
        assert load_config(config).experiment == exp.name
    numero = exp.name.split("-")[0]
    assert all(p.name.startswith(f"test_{numero}") for p in exp.glob("tests/*.py"))


def test_cada_experimento_esta_en_el_indice():
    indice = (RAIZ / "experiments" / "INDEX.md").read_text(encoding="utf-8")
    assert [e.name for e in EXPERIMENTOS[1:] if f"({e.name}/README.md)" not in indice] == []
