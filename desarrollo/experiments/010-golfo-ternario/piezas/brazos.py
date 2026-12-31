"""Los brazos del 010 y la conversión de D y T a GPT-NeoX de Hugging Face.

D: el baseline. T: D con las matrices de los bloques ternarias. B: nuestro TinyLM (BitNet b1.58).
"""
import torch
import torch.nn.functional as F
from torch import nn

from cervanteslabs.models.tinylm import ModelConfig, TinyLM
from cervanteslabs.quant.ternary import ternarize_weight
from golfo_model import GPT

VOCAB, CTX = 16384, 1000
MODELO = {"layers": 12, "width": 768, "heads": 12, "mlp": 3072}


class Ternario(nn.Linear):
    """nn.Linear (con sesgo) que usa sus pesos ternarizados; el gradiente pasa recto (STE)."""

    def ternarizado(self):
        trits, escala = ternarize_weight(self.weight)
        return trits * escala

    def forward(self, x):
        w = self.weight + (self.ternarizado() - self.weight).detach()
        return F.linear(x, w, self.bias)


def construir(brazo: str, modelo: dict = MODELO, vocab: int = VOCAB, ctx: int = CTX) -> nn.Module:
    if brazo == "B":
        return TinyLM(ModelConfig(vocab_size=vocab, d_model=modelo["width"], n_layers=modelo["layers"],
                                  n_heads=modelo["heads"], d_ff=modelo["mlp"], max_len=ctx))
    lineal = {"D": nn.Linear, "T": Ternario}[brazo]
    return GPT(vocab, context=ctx, lineal=lineal, **modelo)


def pesos_finales(net: nn.Module) -> dict:
    """state_dict de D o T con los pesos que se usan al inferir (los de T, ya ternarizados)."""
    sd = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    for nombre, m in net.named_modules():
        if isinstance(m, Ternario):
            sd[f"{nombre}.weight"] = m.ternarizado().detach().cpu()
    return sd


_CAPAS = [("ln1", "input_layernorm"), ("ln2", "post_attention_layernorm"), ("proj", "attention.dense"),
          ("up", "mlp.dense_h_to_4h"), ("down", "mlp.dense_4h_to_h")]
_SUELTOS = [("emb.weight", "gpt_neox.embed_in.weight"), ("ln.weight", "gpt_neox.final_layer_norm.weight"),
            ("ln.bias", "gpt_neox.final_layer_norm.bias")]


def a_neox(sd: dict, modelo: dict = MODELO) -> dict:
    """Nombres de GPT a los de GPT-NeoX (como save_hf del golfo)."""
    heads, hd = modelo["heads"], modelo["width"] // modelo["heads"]
    new = {hf: sd[n] for n, hf in _SUELTOS}
    for i in range(modelo["layers"]):
        a, b = f"blocks.{i}.", f"gpt_neox.layers.{i}."
        for p in ("weight", "bias"):
            for n, hf in _CAPAS:
                new[f"{b}{hf}.{p}"] = sd[f"{a}{n}.{p}"]
            t = sd[f"{a}qkv.{p}"]  # aquí el orden es [q|k|v] y GPT-NeoX lo quiere por cabeza
            t = t.reshape(3, heads, hd, *t.shape[1:]).transpose(0, 1).reshape(t.shape)
            new[f"{b}attention.query_key_value.{p}"] = t.contiguous()
    return new


def desde_neox(hf: dict, modelo: dict = MODELO) -> dict:
    """La inversa de a_neox."""
    heads, hd = modelo["heads"], modelo["width"] // modelo["heads"]
    sd = {n: hf[nombre] for n, nombre in _SUELTOS}
    for i in range(modelo["layers"]):
        a, b = f"blocks.{i}.", f"gpt_neox.layers.{i}."
        for p in ("weight", "bias"):
            for n, nombre in _CAPAS:
                sd[f"{a}{n}.{p}"] = hf[f"{b}{nombre}.{p}"]
            t = hf[f"{b}attention.query_key_value.{p}"]
            t = t.reshape(heads, 3, hd, *t.shape[1:]).transpose(0, 1).reshape(t.shape)
            sd[f"{a}qkv.{p}"] = t.contiguous()
    return sd


def guardar_hf(net: nn.Module, out, tokenizer: str, modelo: dict = MODELO, vocab: int = VOCAB, ctx: int = CTX):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, PreTrainedTokenizerFast

    cfg = GPTNeoXConfig(
        vocab_size=vocab, hidden_size=modelo["width"], num_hidden_layers=modelo["layers"],
        num_attention_heads=modelo["heads"], intermediate_size=modelo["mlp"], hidden_act="gelu",
        max_position_embeddings=ctx, use_parallel_residual=False, tie_word_embeddings=True, rope_theta=10000.0,
        rotary_pct=1.0, attention_bias=True, layer_norm_eps=1e-5, attention_dropout=0.0, hidden_dropout=0.0,
        bos_token_id=0, eos_token_id=1)
    hf = GPTNeoXForCausalLM(cfg)
    missing, unexpected = hf.load_state_dict(a_neox(pesos_finales(net), modelo), strict=False)
    hf.tie_weights()
    assert not unexpected and set(missing) <= {"embed_out.weight", "lm_head.weight"}, (missing, unexpected)
    hf.save_pretrained(out)
    PreTrainedTokenizerFast(tokenizer_file=str(tokenizer), bos_token="<bos>", eos_token="<eos>",
                            clean_up_tokenization_spaces=False).save_pretrained(out)
