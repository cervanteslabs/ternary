# 006 · Memoria y velocidad en la RTX 4070

**Estado:** medido (2026-12-28)

## Pregunta

¿Qué tamaños de modelo se pueden entrenar en la RTX 4070 de 12 GB, y a qué velocidad?

## Diseño

Pico de memoria y tok/s de unos pocos pasos ([medir_memoria.py](scripts/medir_memoria.py)), con datos
aleatorios. STE + AdamW (FP32), autocast BF16, secuencia 512, vocabulario 16k, `d_ff` = 4 × ancho.
B es el ternario BitNet b1.58; A, el mismo `TinyLM` en coma flotante.

| Modelo (sin embeddings) | Ancho | Capas | Cabezas |
|---|---|---|---|
| 25M | 512 | 8 | 8 |
| 100M | 896 | 10 | 8 |
| 126M | 1024 | 10 | 8 |
| 300M | 1280 | 15 | 10 |
| 500M | 1536 | 18 | 12 |
| 1B | 2048 | 20 | 16 |

## Predicciones y criterio

No se anotaron antes de medir: es una medición, no contrasta una hipótesis.

## Cómo reproducirlo

Con la GPU libre:

```bash
scripts/lanzar.sh 006-memoria    uv run python experiments/006-memoria-4070/scripts/medir_memoria.py
scripts/lanzar.sh 006-memoria-fp uv run python experiments/006-memoria-4070/scripts/medir_memoria.py --fp
```

El 500M se midió caso a caso (`--caso`).

## Resultados

Cada celda: pico en GiB · miles de tok/s.

### B (ternario)

| Modelo | Lote | nada | checkpoint | compile | compile + checkpoint |
|---|---|---|---|---|---|
| 25M | 32 | 8.78 · 51.4k | 4.11 · 34.5k | 6.27 · 150.7k | 4.07 · 128.8k |
| 25M | 8 | 2.53 · 61.7k | 1.32 · 44.3k | 1.89 · 134.8k | 1.31 · 116.4k |
| 126M | 32 | no cabe | 5.76 · 12.4k | no cabe | 5.7 · 40.2k |
| 126M | 8 | 5.78 · 19.1k | 2.94 · 13.2k | 4.21 · 42.1k | 2.64 · 35.5k |
| 300M | 32 | no cabe | 8.73 · 6.3k | no cabe | 8.22 · 19.4k |
| 300M | 8 | no cabe | 5.76 · 6.2k | 7.86 · 20.5k | 5.13 · 16.9k |
| 1B | 32 | no cabe | no cabe | no cabe | no cabe |
| 1B | 8 | no cabe | no cabe | no cabe | no cabe |

500M, con `compile` + `checkpoint`:

| Lote | Pico | tok/s |
|---|---|---|
| 8 | 8,35 | 10,1k |
| 16 | 8,85 (10,1 reservados) | 11,3k |
| 32 | no cabe | — |

### A (coma flotante)

| Modelo | Lote | compile | compile + checkpoint |
|---|---|---|---|
| 25M | 32 | 6.27 · 150.4k | 4.07 · 128.6k |
| 25M | 8 | 1.89 · 127.5k | 1.31 · 117.9k |
| 100M | 32 | 10.14 · 58.7k | 5.26 · 49.2k |
| 100M | 8 | 3.63 · 52.8k | 2.27 · 44.5k |
| 126M | 32 | no cabe | 5.7 · 40.3k |
| 126M | 8 | 4.21 · 41.8k | 2.64 · 36.1k |
| 300M | 32 | no cabe | 8.22 · 19.4k |
| 300M | 8 | 7.86 · 20.8k | 5.13 · 17.3k |

### Lectura

- Con `compile` + `checkpoint` entran hasta 300M con lote 32 y 500M con lote 16. 1B no cabe.
- A y B ocupan lo mismo. Sin `compile`, A es 1,45x más rápido que B (25M, lote 32: 74,7k frente a 51,4k);
  compilados, los dos quedan en unos 150k.
- `checkpoint` cuesta en torno a un 15 % de velocidad con `compile` y un 30 % sin él.

### Tiempos estimados

Extrapolados de tok/s, con `compile` + `checkpoint`; un brazo.

| Modelo | Lote | 500M tokens | ~20 tokens por parámetro |
|---|---|---|---|
| 100M | 32 | 2,8 h | 11 h (2.000M) |
| 500M | 16 | 12 h | 10 días (10.000M) |

## Limitaciones

- Pocos pasos, con la GPU vacía: sin datos, validación ni guardado.
- Solo STE + AdamW. No mide los optimizadores sin latentes (C, C2), `looped` ni el disperso.
- Con lote menor que 32 cambia el entrenamiento; el bucle no acumula gradiente.
- `compile` no da los mismos bits: no comparar runs compilados con runs sin compilar.
- No se ha comprobado en la GPU que con `checkpoint` salga la misma pérdida (en CPU, mismos gradientes).
