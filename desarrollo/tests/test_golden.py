"""Tests de referencia: la red que impide que un cambio altere experimentos anteriores.

Entrenan de verdad, a través de la línea de comandos, un modelo diminuto en CPU y comparan
pérdidas, pesos y respuestas con los guardados en tests/golden/. Los valores se capturaron con
el código original del experimento 001, antes de reestructurar.

Si uno falla, el cambio ha modificado el comportamiento. Regenerarlos (UPDATE_GOLDEN=1) solo
es correcto cuando ese cambio de comportamiento es intencionado, y hay que decir por qué en el commit.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

RAIZ = Path(__file__).resolve().parent.parent
GOLDEN = RAIZ / "tests" / "golden"
UPDATE = os.environ.get("UPDATE_GOLDEN") == "1"

SALAS = ["salón", "baño", "cocina", "garaje", "terraza", "pasillo"]
CONFIG = """\
name: tiny
experiment: 001-ordenes-json
data_dir: datos
tokenizer: tokenizers/es-4k.json
model: {d_model: 32, n_layers: 2, n_heads: 4, d_ff: 64, max_len: 64}
quant: {escala: media, umbral: 0.5, bits_activacion: 8, transicion_inicio: 0.25, transicion_fin: 0.50}
train: {steps: 12, batch_size: 8, lr: 0.01, warmup: 3, weight_decay: 0.1, wd_off_at: 0.5, seed: 0, log_every: 3}
"""


def preparar(tmp: Path) -> Path:
    """Carpeta de trabajo aislada: mismos tokenizer y experimentos, datos y runs propios."""
    for nombre in ("tokenizers", "experiments"):
        (tmp / nombre).symlink_to(RAIZ / nombre)
    (tmp / "datos").mkdir()
    filas = [{"text": f"{verbo} la luz: {sala}", "answer": json.dumps({"i": "luz", "sala": sala}, ensure_ascii=False)}
             for verbo in ("enciende", "apaga", "quita", "pon") for sala in SALAS]
    for nombre, trozo in (("train", filas), ("val", filas[:6]), ("test_1_frases", filas[:5])):
        (tmp / "datos" / f"{nombre}.jsonl").write_text(
            "".join(json.dumps(f, ensure_ascii=False) + "\n" for f in trozo), encoding="utf-8")
    (tmp / "config.yaml").write_text(CONFIG, encoding="utf-8")
    return tmp


def ejecutar(cwd: Path, modulo: str, *args: str) -> str:
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1",
           "PYTHONPATH": str(RAIZ / "src")}
    r = subprocess.run([sys.executable, "-m", modulo, *args], cwd=cwd, env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    return r.stdout


def resumen_del_run(run: Path) -> dict:
    ck = torch.load(run / "ckpt.pt", weights_only=True)
    metricas = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines()]
    evaluacion = json.loads((run / "eval.json").read_text())
    errores = (run / "errores_test_1_frases.jsonl").read_text().splitlines()
    return {
        "metricas": [{k: m[k] for k in ("step", "loss", "val_loss", "lr", "lam")} for m in metricas],
        "pesos": {k: [v.double().sum().item(), v.double().abs().sum().item()] for k, v in ck["model"].items()},
        "evaluacion": {k: evaluacion[k] for k in
                       ("params_total", "params_ternarizables", "MB_ternario", "MB_fp16", "frac_ceros", "splits")},
        "respuestas": [json.loads(e)["pred"] for e in errores],
    }


def comparar(obtenido, esperado, donde="raíz"):
    if isinstance(esperado, dict):
        assert obtenido.keys() == esperado.keys(), donde
        for k in esperado:
            comparar(obtenido[k], esperado[k], f"{donde}.{k}")
    elif isinstance(esperado, list):
        assert len(obtenido) == len(esperado), donde
        for i, (a, b) in enumerate(zip(obtenido, esperado)):
            comparar(a, b, f"{donde}[{i}]")
    elif isinstance(esperado, float):
        assert obtenido == pytest.approx(esperado, rel=1e-5, abs=1e-7), donde
    else:
        assert obtenido == esperado, donde


@pytest.mark.parametrize("mode", ["ternary", "fp", "transition"])
def test_entrenamiento_igual_que_la_referencia(tmp_path, mode):
    preparar(tmp_path)
    ejecutar(tmp_path, "cervanteslabs.train", "config.yaml", "--mode", mode)
    obtenido = resumen_del_run(tmp_path / "runs" / "001-ordenes-json" / f"tiny-{mode}-s0")
    fichero = GOLDEN / f"train_{mode}.json"
    if UPDATE:
        fichero.write_text(json.dumps(obtenido, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    comparar(obtenido, json.loads(fichero.read_text(encoding="utf-8")))


def test_los_checkpoints_antiguos_siguen_cargando():
    """golden/run_v1 lo guardó el código original: debe dar los mismos logits para siempre."""
    from cervanteslabs.checkpoint import load_run

    model, _, _ = load_run(GOLDEN / "run_v1", "cpu")
    with torch.no_grad():
        logits = model(torch.tensor([[1, 50, 300, 2000, 2]]))
    torch.testing.assert_close(logits, torch.load(GOLDEN / "run_v1" / "logits.pt", weights_only=True))
