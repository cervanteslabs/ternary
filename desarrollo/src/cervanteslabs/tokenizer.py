"""Envoltorio del tokenizer BPE (se crea con `python -m cervanteslabs.train_tokenizer`).

El vocabulario y los ids especiales salen del fichero: no hay números escritos a mano.
"""
from tokenizers import Tokenizer as _HFTokenizer


class Tokenizer:
    def __init__(self, path):
        self.path = str(path)
        self._tok = _HFTokenizer.from_file(self.path)
        self.vocab_size = self._tok.get_vocab_size()
        self.pad, self.bos, self.sep, self.eos = (
            self._tok.token_to_id(t) for t in ("<pad>", "<bos>", "<sep>", "<eos>"))
        if None in (self.pad, self.bos, self.sep, self.eos):
            raise ValueError(f"faltan tokens especiales en {path}")

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        """En paralelo (Rust), mucho más rápido que de uno en uno."""
        return [e.ids for e in self._tok.encode_batch(texts, add_special_tokens=False)]

    def prompts(self, texts: list[str]) -> list[list[int]]:
        """[BOS] orden [SEP]"""
        return [[self.bos, *ids, self.sep] for ids in self.encode_batch(texts)]

    def decode(self, ids: list[int]) -> str:
        return self._tok.decode(ids, skip_special_tokens=True)
