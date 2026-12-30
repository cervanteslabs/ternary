import json

import pytest
import torch

from cervanteslabs.tasks.pairs import IGNORAR, batch_width, build_tensors
from cervanteslabs.generate import generate
from cervanteslabs.models import ModelConfig, TinyLM
from cervanteslabs.quant import BitLinear, set_lambda, ternarize_weight
from cervanteslabs.tokenizer import Tokenizer


@pytest.fixture(scope="module")
def tok():
    return Tokenizer("tokenizers/es-4k.json")


def small_model(tok, max_len=64):
    torch.manual_seed(0)
    return TinyLM(ModelConfig(vocab_size=tok.vocab_size, d_model=64, n_layers=2, n_heads=4,
                              d_ff=128, max_len=max_len))


def test_tokenizer_reconstruye_exacto(tok):
    text = 'dile a Begoña que llego a las 07:30 {"i":"alarma"} ¿vale?'
    assert tok.decode(tok.encode_batch([text])[0]) == text


def test_solo_se_aprende_la_respuesta(tok, tmp_path):
    rows = [{"text": "apaga la luz del salón", "answer": '{"i":"luz"}'},
            {"text": "hola", "answer": '{"i":"x"}'}]
    f = tmp_path / "d.jsonl"
    f.write_text("".join(json.dumps(r) + "\n" for r in rows))
    x, y, lengths = build_tensors(f, tok, 64)
    for row, inp, tgt, n in zip(rows, x, y, lengths):
        learned = tgt[tgt != IGNORAR].tolist()
        assert tok.decode(learned) == row["answer"] and learned[-1] == tok.eos
        assert (inp[n:] == tok.pad).all()
    assert batch_width(lengths, torch.tensor([1]), x.size(1)) % 8 in (0, x.size(1) % 8)


def test_pesos_ternarios():
    trits, scale = ternarize_weight(torch.tensor([0.8, -0.1, 0.4, -1.1]))
    assert trits.tolist() == [1, 0, 1, -1] and scale.item() == pytest.approx(0.6)


def test_lambda_cero_es_una_capa_normal():
    layer = BitLinear(8, 4)
    layer.lam = 0.0
    x = torch.randn(3, 8)
    assert torch.equal(layer(x), x @ layer.weight.T)


def test_el_gradiente_atraviesa_la_cuantizacion():
    layer = BitLinear(8, 4)
    layer(torch.randn(3, 8)).sum().backward()
    assert layer.weight.grad.abs().sum() > 0


@pytest.mark.parametrize("lam", [0.0, 1.0])
def test_generar_en_lote_igual_que_de_una_en_una(tok, lam):
    model = small_model(tok)
    set_lambda(model, lam)
    texts = ["hola", "despiértame a las siete y media de la tarde"]
    together = generate(model, tok, texts, max_new=8)
    assert together == [generate(model, tok, [t], max_new=8)[0] for t in texts]
