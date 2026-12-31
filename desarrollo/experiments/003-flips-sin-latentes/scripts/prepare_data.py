"""FineWeb-2 español -> tokenizer de 16k + train.bin / val.bin (uint16).

Uso (desde la raíz): scripts/lanzar.sh 003-datos uv run python experiments/003-flips-sin-latentes/scripts/prepare_data.py
Los documentos de validación se apartan antes de entrenar el tokenizer y nunca entran en train.
"""
import hashlib
import json
from array import array
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

FICHERO = "datasets/HuggingFaceFW/fineweb-2/data/spa_Latn/train/000_00000.parquet"
SALIDA = Path("data/003-flips")
TOKENIZER = Path("tokenizers/es-16k.json")
CARACTERES = 2_300_000_000
CARACTERES_TOKENIZER = 150_000_000
TOKENS_VAL, TOKENS_TRAIN = 5_000_000, 520_000_000
ESPECIALES = ["<pad>", "<bos>", "<sep>", "<eos>"]


def leer() -> list[str]:
    docs, vistos, n = [], set(), 0
    with HfFileSystem().open(FICHERO, "rb", block_size=16 * 2**20) as f:
        for lote in pq.ParquetFile(f).iter_batches(batch_size=4000, columns=["text"]):
            for texto in lote.column(0).to_pylist():
                h = hashlib.blake2b(texto.encode(), digest_size=8).digest()
                if h not in vistos:
                    vistos.add(h)
                    docs.append(texto)
                    n += len(texto)
            print(f"{n / 1e6:.0f}M caracteres, {len(docs)} documentos", flush=True)
            if n >= CARACTERES:
                return docs
    return docs


def entrenar_tokenizer(docs: list[str]) -> Tokenizer:
    muestra, n = [], 0
    for texto in docs:
        muestra.append(texto)
        n += len(texto)
        if n >= CARACTERES_TOKENIZER:
            break
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Digits(individual_digits=True),
        pre_tokenizers.ByteLevel(add_prefix_space=False),
    ])
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(muestra, trainers.BpeTrainer(
        vocab_size=16000, special_tokens=ESPECIALES,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    TOKENIZER.parent.mkdir(exist_ok=True)
    tok.save(str(TOKENIZER))
    return tok


def codificar(tok: Tokenizer, docs: list[str], limite: int, destino: Path) -> tuple[int, int]:
    """Escribe los documentos separados por <eos>. Devuelve (tokens, documentos usados)."""
    eos, total, usados = tok.token_to_id("<eos>"), 0, 0
    with open(destino, "wb") as f:
        for i in range(0, len(docs), 1000):
            for enc in tok.encode_batch(docs[i:i + 1000], add_special_tokens=False):
                ids = enc.ids + [eos]
                array("H", ids).tofile(f)
                total += len(ids)
                usados += 1
                if total >= limite:
                    return total, usados
    return total, usados


def main():
    SALIDA.mkdir(parents=True, exist_ok=True)
    docs = leer()
    # Val: los primeros documentos. Train y tokenizer: solo los que vienen después.
    n, corte = 0, 0
    while n < TOKENS_VAL * 4.5:  # caracteres de sobra para 5M de tokens
        n += len(docs[corte])
        corte += 1
    val, train = docs[:corte], docs[corte:]
    tok = entrenar_tokenizer(train)
    print(f"tokenizer: {tok.get_vocab_size()} tokens", flush=True)
    meta = {"fuente": FICHERO}
    for nombre, lista, limite in (("val", val, TOKENS_VAL), ("train", train, TOKENS_TRAIN)):
        ruta = SALIDA / f"{nombre}.bin"
        tokens, usados = codificar(tok, lista, limite, ruta)
        with open(ruta, "rb") as f:
            sha = hashlib.file_digest(f, "sha256").hexdigest()
        meta[nombre] = {"tokens": tokens, "documentos": usados, "sha256": sha}
        print(nombre, meta[nombre], flush=True)
    (SALIDA / "manifiesto.jsonl").write_text(json.dumps(meta) + "\n")


if __name__ == "__main__":
    main()
