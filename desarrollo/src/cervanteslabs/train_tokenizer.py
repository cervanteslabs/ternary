"""Entrena un tokenizer BPE de bytes con Wikipedia en español y los JSONL que se le den.

Uso (desde la raíz del repo):
    uv run python -m cervanteslabs.train_tokenizer --jsonl data/001-ordenes-json/train.jsonl
Los datos de los tests no se usan.
"""
import argparse

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

from .tasks.pairs import read_jsonl

ESPECIALES = ["<pad>", "<bos>", "<sep>", "<eos>"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--vocab", type=int, default=4000)
    ap.add_argument("--wiki-mb", type=int, default=60, help="millones de caracteres de Wikipedia")
    ap.add_argument("--salida", default="tokenizers/es-4k.json")
    ap.add_argument("--jsonl", nargs="+", required=True, help="ficheros {text, answer} a incluir")
    args = ap.parse_args()

    shard = hf_hub_download("wikimedia/wikipedia", "20231101.es/train-00005-of-00013.parquet",
                            repo_type="dataset", local_dir="data/wikipedia-es")
    articulos = pq.read_table(shard, columns=["text"])["text"].to_pylist()
    wiki, n = [], 0
    for texto in articulos:
        if n >= args.wiki_mb * 1_000_000:
            break
        wiki.append(texto)
        n += len(texto)
    ordenes = [s for f in args.jsonl for r in read_jsonl(f) for s in (r["text"], r["answer"])]
    print(f"Wikipedia: {len(wiki)} artículos, {n / 1e6:.0f}M caracteres")
    print(f"JSONL:     {len(ordenes) // 2} ejemplos, {sum(map(len, ordenes)) / 1e6:.1f}M caracteres")

    tok = Tokenizer(models.BPE())
    # Los dígitos van sueltos: así '07:30' se compone siempre igual y es más fácil de aprender.
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(wiki + ordenes, trainers.BpeTrainer(
        vocab_size=args.vocab, special_tokens=ESPECIALES,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    tok.save(args.salida)
    print(f"Guardado {args.salida} con {tok.get_vocab_size()} tokens")


if __name__ == "__main__":
    main()
