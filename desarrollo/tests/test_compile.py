"""train.compile: entrena igual, se puede reanudar y el checkpoint se carga como siempre."""
import json

import pytest
import torch

from test_golden import ejecutar, preparar


def test_compilado_reanuda_y_carga_como_sin_compilar(tmp_path, monkeypatch):
    from cervanteslabs.checkpoint import load_run

    preparar(tmp_path)
    runs = tmp_path / "runs" / "001-ordenes-json"
    args = ("config.yaml", "--set", "train.compile=true")
    ejecutar(tmp_path, "cervanteslabs.train", "config.yaml", "--tag", "normal")
    ejecutar(tmp_path, "cervanteslabs.train", *args, "--tag", "seguido")
    ejecutar(tmp_path, "cervanteslabs.train", *args, "--tag", "cortado", "--stop-after", "7")
    ejecutar(tmp_path, "cervanteslabs.train", "--resume", str(runs / "tiny-ternary-s0-cortado"))

    def perdidas(tag):
        lineas = (runs / f"tiny-ternary-s0-{tag}" / "metrics.jsonl").read_text().splitlines()
        return [json.loads(l)["loss"] for l in lineas]

    assert perdidas("cortado") == pytest.approx(perdidas("seguido"), abs=1e-4)
    assert perdidas("seguido") == pytest.approx(perdidas("normal"), abs=1e-2)
    monkeypatch.chdir(tmp_path)
    pesos = [torch.load(runs / f"tiny-ternary-s0-{t}" / "ckpt.pt", weights_only=True)["model"] for t in ("normal", "seguido")]
    assert pesos[0].keys() == pesos[1].keys()
    load_run("runs/001-ordenes-json/tiny-ternary-s0-seguido", "cpu")
