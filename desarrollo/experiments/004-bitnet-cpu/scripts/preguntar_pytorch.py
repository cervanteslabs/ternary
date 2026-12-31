"""Responde preguntas.txt con el modelo original en PyTorch (CPU), igual que preguntar_cpp.sh.

Usa su propio entorno (transformers fijado por la ficha del modelo), ver el README.
"""
import sys
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

modelo_dir = sys.argv[1]
preguntas = (Path(__file__).resolve().parents[1] / "preguntas.txt").read_text().splitlines()

torch.set_num_threads(4)
tok = AutoTokenizer.from_pretrained(modelo_dir)
model = AutoModelForCausalLM.from_pretrained(modelo_dir, torch_dtype=torch.bfloat16).eval()

for q in preguntas:
    texto = tok.apply_chat_template(
        [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
    )
    ids = tok(texto, return_tensors="pt", add_special_tokens=not texto.startswith(tok.bos_token))
    n = ids["input_ids"].shape[1]
    t0 = time.time()
    salida = model.generate(**ids, max_new_tokens=80, do_sample=False, pad_token_id=tok.eos_token_id)
    nuevos = salida[0][n:]
    print(f"== {q}\n{tok.decode(nuevos, skip_special_tokens=True)}")
    print(f"[{len(nuevos) / (time.time() - t0):.1f} tokens/s]\n", flush=True)
