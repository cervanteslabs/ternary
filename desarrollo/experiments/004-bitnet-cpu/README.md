# 004 · BitNet 2B4T en CPU

**Estado:** cerrado

## Pregunta

¿Qué ocupa, qué velocidad tiene y qué calidad da BitNet b1.58 2B4T en CPU con bitnet.cpp?

## Diseño

- Modelo oficial de Microsoft (MIT), sin entrenar nada: [GGUF](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf) para bitnet.cpp y [original](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T) para PyTorch ([informe](https://arxiv.org/abs/2504.12285)). CPU Ryzen 7 7700X.
- Velocidad y memoria con `llama-bench` y pico de RSS (contexto 2048).
- Calidad: las nueve preguntas de [preguntas.txt](preguntas.txt) (programación, razonamiento, cultura), greedy y sin penalizaciones.
- Los mismos prompts en PyTorch (`transformers`) para separar fallos del modelo de fallos de bitnet.cpp.

## Predicciones y criterio

No se escribieron antes de medir la velocidad ni las primeras respuestas. Para la comparación: si PyTorch responde bien y bitnet.cpp no, el fallo está en bitnet.cpp.

## Cómo reproducirlo

Desde la raíz del repo. bitnet.cpp y los modelos quedan en `../bitnet.cpp`.

```bash
experiments/004-bitnet-cpu/scripts/compilar.sh
experiments/004-bitnet-cpu/scripts/preguntar_cpp.sh

cd ../bitnet.cpp
uv venv -p 3.12 pt-venv
VIRTUAL_ENV=$PWD/pt-venv uv pip install torch --index-url https://download.pytorch.org/whl/cpu
VIRTUAL_ENV=$PWD/pt-venv uv pip install accelerate "git+https://github.com/huggingface/transformers.git@096f25ae1f501a084d8ff2dcaf25fbc2bd60eba4"
pt-venv/bin/python -c 'from huggingface_hub import snapshot_download as d; d("microsoft/bitnet-b1.58-2B-4T", local_dir="models/2b4t-hf")'
cd -
scripts/lanzar.sh 004-pytorch $PWD/../bitnet.cpp/pt-venv/bin/python experiments/004-bitnet-cpu/scripts/preguntar_pytorch.py $PWD/../bitnet.cpp/models/2b4t-hf
```

## Resultados

GGUF I2_S de 1,19 GB; pico de RAM 1,39 GB. Compilado con clang 21, con el experimento 003 entrenando en GPU a la vez:

| Hilos | Prompt (tokens/s) | Generación (tokens/s) |
|---|---|---|
| 1 | 103 | 15 |
| 2 | 201 | 26 |
| 4 | 389 | 38 |

Calidad, mismas nueve preguntas y 80 tokens como máximo:

| Motor | Correctas | Generación, 4 hilos |
|---|---|---|
| bitnet.cpp `0b341e5` sin tocar | 4 de 9, con bucles | 38 tokens/s |
| bitnet.cpp con ReLU² | 8 de 9 | 38 tokens/s |
| PyTorch (`transformers`) | 8 de 9 | 9 tokens/s |

La novena (la del tren) se corta antes de dar la cifra.

**Causa:** bitnet.cpp calculaba la FFN con SiLU y el modelo está entrenado con ReLU² (`hidden_act: relu2`). Está en `3rdparty/llama.cpp/src/models/bitnet.cpp`; `compilar.sh` lo corrige.

## Limitaciones

Nueve preguntas sirven para detectar un modelo roto, no para medir calidad. Solo un equipo y solo x86.
