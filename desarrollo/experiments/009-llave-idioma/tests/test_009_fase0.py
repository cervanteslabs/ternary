"""Fase 0: lotes repartidos por lengua, bytes por token, BPB y coseno entre gradientes."""
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer as HF, decoders, models, pre_tokenizers, trainers

from cervanteslabs.models import build_model
from cervanteslabs.registry import load_file
from cervanteslabs.tokenizer import Tokenizer

E = Path(__file__).resolve().parents[1]
Task = load_file(E / "task.py").Task
comparar = load_file(E / "piezas/monitor.py").comparar
TEXTO = ["La información está aquí.", "Informazioa hemen dago.", "La informació és aquí, què?"] * 50


@pytest.fixture(scope="module")
def datos(tmp_path_factory):
    d = tmp_path_factory.mktemp("009")
    hf = HF(models.BPE())
    hf.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    hf.decoder = decoders.ByteLevel()
    hf.train_from_iterator(TEXTO, trainers.BpeTrainer(
        vocab_size=300, special_tokens=["<bos>", "<eos>", "<pad>", "<sep>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    hf.save(str(d / "tokenizer.json"))
    np.save(d / "es.npy", np.full((40, 9), 5, np.uint16))   # lengua reconocible por su token
    np.save(d / "eu.npy", np.full((20, 9), 6, np.uint16))
    np.save(d / "val.npy", np.arange(60 * 9).reshape(60, 9).astype(np.uint16) % 290 + 4)
    np.save(d / "val_lang.npy", np.array(["es", "eu", "ca"] * 20))
    (d / "es+eu").mkdir()
    (d / "es+eu" / "mezcla.json").write_text(json.dumps({"es": 40, "eu": 20}))
    return d


def test_el_lote_sigue_la_proporcion_de_la_mezcla(datos):
    t = Task(datos / "es+eu", Tokenizer(datos / "tokenizer.json"), 8)
    x, y = t.sample_batch(torch.Generator().manual_seed(0), 6)
    assert x.shape == y.shape == (6, 8)
    assert (x[:4] == 5).all() and (x[4:] == 6).all()  # 2/3 es, 1/3 eu
    with pytest.raises(ValueError):
        t.sample_batch(torch.Generator(), 4)
    with pytest.raises(ValueError):
        Task(datos / "es+eu", Tokenizer(datos / "tokenizer.json"), 16)


def test_los_bytes_por_token_suman_los_del_texto(datos):
    tok = Tokenizer(datos / "tokenizer.json")
    n = load_file(E / "task.py").bytes_por_token(tok)
    for s in TEXTO[:3]:
        assert n[tok.encode_batch([s])[0]].sum() == len(s.encode("utf-8"))
    assert (n[[tok.bos, tok.eos, tok.pad, tok.sep]] == 0).all()


def test_el_bpb_es_la_perdida_por_byte(datos):
    tok = Tokenizer(datos / "tokenizer.json")
    t = Task(datos / "es+eu", tok, 8)
    model, _ = build_model({"d_model": 32, "n_layers": 1, "n_heads": 2, "d_ff": 64, "max_len": 8}, tok.vocab_size)
    r = t.evaluate(model.eval(), None)
    assert set(r) == {"es", "eu", "ca"}  # todas las lenguas de validación
    for v in r.values():
        assert v["bpb"] == pytest.approx(v["loss"] * v["tokens"] / v["bytes"] / math.log(2), rel=1e-3)


def test_el_coseno_entre_gradientes():
    a = [torch.randn(4, 4), torch.randn(4, 4)]
    igual = comparar(a, a, [0, 1])
    assert igual["cos"] == pytest.approx(1) and igual["opuestos"] == 0
    contrario = comparar(a, [-g for g in a], [0, 1])
    assert contrario["cos"] == pytest.approx(-1) and contrario["opuestos"] == 1
    assert contrario["bloques"] == pytest.approx([-1, -1])
