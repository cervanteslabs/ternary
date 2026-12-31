# 010 · Baseline de Parámetro golfo con pesos ternarios

**Estado:** cerrado (2026-12-30)

**Respuesta:** ternarizar solo los pesos cuesta **0,073 BPB** (1,2416 frente a 1,1688). Con las piezas de BitNet, 0,051.

## Pregunta

¿Cuánto BPB pierde el [baseline de Parámetro golfo](https://github.com/cervanteslabs/parametro-golfo/tree/main/baseline)
(~100M, 500M tokens) si sus matrices se entrenan ternarias y no se cambia nada más?

## Diseño

**Modelo:** el del baseline. 12 capas, ancho 768, 12 cabezas, MLP 3.072, contexto 1.000, RoPE, LayerNorm, GELU,
sesgos y embeddings atados a la salida. 97,6M de parámetros.

**Ternario, solo en los pesos:** `qkv`, `proj`, `up` y `down` (84,9M, el 87 %) con STE, escala media por matriz y umbral 0,5.
Embeddings, sesgos y normas en coma flotante. Sin las piezas de BitNet (SubLN, ReLU², activaciones INT8) y sin FP4.

| Brazo | Qué es | Se entrena |
|---|---|---|
| D | El baseline denso: 1,1688 de BPB, [pesos publicados](https://huggingface.co/rubenfb23/parametro-golfo-baseline) | no |
| T | D con los pesos ternarios | sí |
| B | T con las piezas de BitNet: activaciones INT8, sin sesgos, RMSNorm + SubLN y ReLU² | sí |

**Código:** copia de `baseline/train.py` y `model.py` del golfo (commit `cdff367`, Apache-2.0), cambiando solo el modelo
y añadiendo validación y registro. Admite varias GPU.

**Datos y receta:** los del baseline. Las 500.000 primeras filas en orden y su tokenizador; lote 128 x 1.000,
3.906 pasos, AdamW (β 0,9 y 0,95, weight decay 0,1), warmup 2 %, coseno hasta el 10 %, recorte 1,0, BF16, semilla 101.
Microlotes acumulados según la GPU (8 en la 4070).

**Validación** (para elegir el lr; el examen no): filas a partir de la 500.000, fuera del minigolfo.

**Presupuesto** (6 x parámetros x tokens entrenados; el contexto de 1.000 es el largo de cada fila):
500.000 filas x 1.000 = 500M tokens; 3.906 pasos x 128 filas x 1.000 = 499.968.000.
6 x 97.638.912 x 499.968.000 = 2,929 x 10¹⁷ FLOPs, dentro de los 3 x 10¹⁷.

**Pasos**, para T y para B:

1. 50M con lr 0,0006 / 0,0012 / 0,0024 / 0,0048 (calendario completo sobre 50M).
2. El mejor lr a 500M.

**Métrica:** BPB ponderado del examen oficial ([scripts/examen_golfo.py](../../scripts/examen_golfo.py)),
con checkpoints al 10, 25, 50, 75 y 100 %.

**Envío al golfo** ([guía](https://github.com/cervanteslabs/parametro-golfo/blob/main/leaderboard/README.md)):
T es un solo cambio sobre el baseline. Pide los cinco checkpoints en Hugging Face (safetensors), su evaluación con
`evals/bpb_heldout` (lm-eval), el commit del código y los FLOPs. Como solo cambian los pesos, T se puede exportar a
GPT-NeoX con los pesos ya ternarizados (escala x trit), sin código propio (un test comprueba que da las mismas salidas).

## Predicciones y criterio

Propuestos antes de entrenar.

- **Éxito:** T − D ≤ 0,07 BPB (aproximadamente los 0,15 nats que perdía B frente a A a 25M, en el [007](../007-ternario-fp4/README.md)).
- **Predicción:** T pierde más que eso, porque va sin SubLN.

## Lo que ha hecho la gente

[Clasificación](https://github.com/cervanteslabs/parametro-golfo/blob/main/leaderboard/LEADERBOARD.md) a 2026-12-30, todo sin verificar.
En las descripciones de las PR no aparece nada ternario ni cuantizado.

| Vía | Ejemplo | BPB |
|---|---|---|
| Baseline | | 1,1688 |
| Solo cambiar el optimizador (SOAP, Muon) | #117, #64 | 1,10-1,13 |
| Denso de ~98M con memoria léxica y copia | #81 | 1,03 |
| MoE (~20M activos, ~330M en total) y ~1.900M tokens | #131, #124 | 0,94 |

## Coste

Medido en la RTX 4070 (2026-12-30), 40 pasos con `compile` y microlotes de 8: T y B van a 60k tokens/s entrenando, con
6,2 GiB. Con microlotes de 16 no cabe.

| Brazo | Barrido 4 x 50M | 500M | Total |
|---|---|---|---|
| T | 55 min | 2,3 h | 3,2 h |
| B | 55 min | 2,3 h | 3,2 h |

**FP4 no da más presupuesto:** las reglas no descuentan la cuantización, así que con FP4 ni el modelo ni los tokens pueden crecer.
Solo puede acortar el tiempo en una GPU que lo tenga (en la 4070 no): la literatura mide 1,5-2,3x por paso en densos
([007](../007-ternario-fp4/README.md)), lo que dejaría una tanda de 2,3 h en 1-1,5 h en una GPU igual de rápida en BF16.
No está medido por nosotros.

La tanda completa, con validación, guardado y examen, duró unas 6,7 h. Cada semilla más a 500M son 2,3 h por brazo.

## Cómo reproducirlo

Desde `desarrollo/`, en una máquina con GPU NVIDIA y `uv`. Baja unos 2 GB en `data/`.

```bash
X=experiments/010-golfo-ternario/scripts
uv sync --group golfo
uv run --group golfo python $X/examen.py --publicado                # comprobación: D publicado, ponderado 1,1688
uv run --group golfo python $X/tanda.py --prueba          # minutos: VRAM, tokens/s y horas previstas
uv run --group golfo python $X/tanda.py                   # barrido, 500M y examen de T y B
```

- Usa todas las GPU visibles (`--gpus N` para fijarlas). `--microbatch` es por GPU: 16 por defecto, 8 con 12 GB.
- Si se corta, repetir el mismo comando continúa desde el último checkpoint. Lánzalo en `tmux` o con `nohup`.
- Una sola tanda a la vez en la máquina.

**Qué devolver** (`runs/` no va en git):

```bash
find runs/010-golfo-ternario -name '*.json' -not -path '*/ck_*' -o -name '*.jsonl' -o -name code.tar.gz | tar czf 010-resultados.tar.gz -T -
```

Los pesos quedan en cada run: `ck_XXX/` (Hugging Face, solo D y T) y `pesos/`. Para enviar T al golfo se suben las
carpetas `ck_XXX` a Hugging Face y se evalúan con sus `evals/bpb_heldout`.

## Resultados

Examen v1.2 a 500M, checkpoint final (menos es mejor). RTX 4070, commit `5b49938`, semilla 101.

| Brazo | lr | ES | CA | GL | EU | Ponderado | T o B − D |
|---|---|---|---|---|---|---|---|
| D (publicado) | 0,0006 | 1,0491 | 1,1735 | 1,2297 | 1,3424 | **1,1688** | |
| T | 0,0006 | 1,1106 | 1,2485 | 1,3058 | 1,4324 | **1,2416** | +0,073 |
| B | 0,0012 | 1,0938 | 1,2224 | 1,2855 | 1,4030 | **1,2197** | +0,051 |

| Ponderado por checkpoint | 10 % | 25 % | 50 % | 75 % | 100 % |
|---|---|---|---|---|---|
| T | 1,919 | 1,563 | 1,349 | 1,272 | 1,242 |
| B | 1,927 | 1,494 | 1,333 | 1,253 | 1,220 |

Barrido a 50M (pérdida de validación):

| lr | 0,0006 | 0,0012 | 0,0024 | 0,0048 |
|---|---|---|---|---|
| T | **5,344** | 5,591 | 5,602 | 5,776 |
| B | 5,439 | **5,358** | 5,409 | 5,675 |

- **Criterio (T − D ≤ 0,07):** no se cumple, por 0,003.
- **B gana a T por 0,022**, aun con las activaciones en INT8. Cambian varias piezas a la vez: no se sabe cuál lo consigue.
- D cargado en nuestro código reproduce su 1,1688, así que la evaluación es comparable.

## Limitaciones

- Una semilla por brazo.
- El mejor lr de T es el más bajo del barrido: uno menor podría mejorarlo.
- D no se ha reentrenado aquí: se usan sus pesos publicados.
- Varias GPU sin probar.
- Simula el ternario en el entrenamiento: no mide velocidad ni memoria en inferencia.
