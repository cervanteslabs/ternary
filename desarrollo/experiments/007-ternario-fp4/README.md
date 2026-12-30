# 007 · Entrenamiento ternario en FP4

**Estado:** pasa a 25M y a ~100M (2026-12-29): B4 queda a 0,014 y 0,011 de B a 500M. Falta medir velocidad (fase 4)

## Pregunta

¿Se puede entrenar desde cero un ternario con activaciones y los dos gradientes en FP4 sin perder calidad
frente a hacerlo en BF16?

## Estado del arte

Búsqueda del 2026-12-28, no exhaustiva. Casi todo son preprints sin reproducir; "(resumen)" = solo leído el abstract.

**FP4 denso: funciona y ya hay hardware**

| Trabajo | Escala | Calidad | Velocidad medida |
|---|---|---|---|
| [NVFP4, NVIDIA](https://arxiv.org/abs/2509.25149) | 12B, 10T tokens | pérdida a <1 % de FP8, ~1,5 % al final; 16 % de las lineales en BF16 | no la miden. Pico de tensor cores frente a BF16: 4x (GB200), 6x (GB300) |
| [MXFP4 en MI355X](https://arxiv.org/abs/2605.09825) | 8B | 8-9 % más tokens que FP8 | +20 % por paso frente a FP8; 9-10 % neto |
| [Format-Aware Fusion](https://arxiv.org/html/2610.00053v1) | 8B, GB200 | +0,9 a +2,1 % de pérdida frente a BF16 | 1,5x (Transformer Engine) a 2,0x (kernels propios) frente a BF16 |
| [Full-Stack FP4](https://arxiv.org/abs/2607.04422) | 3B; velocidad en 4 bloques en una RTX 5090 | +0,8 % frente a BF16 | 2,0-2,3x por paso con AdamW |
| [Stable FP4](https://arxiv.org/abs/2607.24953) (resumen) | hasta 7B y 30B MoE | <1,3 % frente a BF16 | no consta |
| [FP4 All the Way](https://arxiv.org/abs/2505.19115) | 7B, FP4 simulado | como BF16 | ninguna (simulado) |

Lo que hace falta para que no diverja:

- Capas finales (y la cabeza) en BF16. Embeddings, normalizaciones y atención (softmax) también.
- **El gradiente de pesos es lo más sensible.** Se estabiliza con transformada de Hadamard; redondeo estocástico en los gradientes.
- NVFP4 (bloques de 16) es mejor que MXFP4 (bloques de 32): MXFP4 necesita un 36 % más de tokens (NVIDIA, 8B).
- Pesos maestros, gradientes acumulados y Adam siguen en FP32.
- El ruido de cuantizar pesa más cuando el gradiente se hace pequeño, al final ([FP4 All the Way](https://arxiv.org/abs/2505.19115)).

**Ternario**

- El entrenamiento habitual (BitNet b1.58) usa STE, maestros FP32 y productos en BF16: no acelera.
- Sin pesos maestros: [DUET](https://arxiv.org/abs/2612.18371) declara superar a STE desde cero (30M-200M y 1B),
  y [ECO](https://arxiv.org/abs/2601.22101) (resumen) igualarlo con FP8. Ahorran memoria; DUET no tarda menos que STE.
- Activaciones de 4 bits: [BitNet v2](https://arxiv.org/abs/2504.18415) (resumen) lo consigue con INT4 y Hadamard,
  continuando un entrenamiento hecho con INT8. No es FP4 ni desde cero.
- No he encontrado pesos ternarios con **gradientes** en FP4, ni activaciones o gradientes ternarios en LLMs.

## Qué se deduce para un ternario

Deducciones propias, no medidas:

1. **{-1, 0, +1} existe exacto en FP4 (E2M1).** Un ternario puede usar el hardware FP4 sin error añadido en los pesos.
2. **Pero va a la velocidad de FP4, no más.** Cada peso ocupa 4 bits en el producto y ningún hardware visto tiene productos ternarios para entrenar.
3. **El gradiente de pesos no usa los pesos** (error × activaciones): ahí ser ternario no aporta nada, y es la parte delicada.
4. Por tanto, frente a un denso en FP4, el ternario no acelera el entrenamiento. Su ventaja sigue estando en la inferencia.

"Ternario puro" (también activaciones y gradientes ternarios) no tiene ni evidencia ni hardware. **No lo recomiendo.**

## Limitaciones que tenemos

La 4070 es el entorno de desarrollo; el entrenamiento final irá en otra GPU, sin decidir. La velocidad que cuenta es la de esa.

- **La 4070 (Ada) no tiene FP4.** Solo se puede simular: mide calidad, no velocidad.
- **RTX 50 (Blackwell de consumo):** tiene FP4, pero sin redondeo estocástico eficiente (Full-Stack FP4), y parte del
  software de entrenamiento NVFP4 no la soporta. Comprobar antes de contar con ella.
- **Alquiler:** una B200 ronda los [8 USD/h](https://www.amcompute.com/insights/b200-and-b300-rental-prices) de lista (dic. 2026).
- **Tamaño:** la evidencia leída es de 1B para arriba. No sabemos cómo se comporta FP4 a 25M-500M.
- **A 25M el producto de matrices no domina el paso** (ver [005](../005-backward-disperso/README.md)). A 500M sí pesa:
  unos 34 TFLOP/s con las cifras del [006](../006-memoria-4070/README.md) (estimado, 6·N por token).

## ¿Se puede acelerar con ternario puro?

Debate del 2026-12-28. Son estimaciones; nada medido.

- El atajo es calcular con planos de bits (AND, XOR, popcount), y solo vale con **los dos** operandos ternarios.
  En el gradiente de pesos, que no usa los pesos, obliga a ternarizar error y activaciones.
- **4070:** el techo por popcount ([guía CUDA](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html))
  es de unos 29 TMAC/s, parecido al de BF16; quizá 2x sumando con LOP3 (sin comprobar).
- **RTX 5090:** unas 8x por debajo de su FP4.
- Cada bit de precisión de más es otro plano: multiplica el coste.
- Un gradiente ternario mete mucho ruido (simulación con vectores sintéticos): quizá hasta 4x más tokens.
- Donde sí ganaría es en hardware propio (FPGA o ASIC).

Lo específico del ternario que se propuso, no calcular el gradiente de pesos en capas que ya no cambian de trit, no se
apoya en los registros del 005 (25M): la fracción que cambia por paso baja unas 10-30x con el lr, pero parecida en
todos los tipos de capa (2,6-4,4·10⁻⁴ al final). Por bloque no se registró.

## Diseño

Mide calidad con FP4 **simulado**; la velocidad queda para la GPU final. B es la versión de referencia
([configs/base.yaml](configs/base.yaml): 25M, FineWeb-2 es, lote 32 x 512, `compile`); los densos usan lr 0,001.

**Receta FP4** (NVFP4: bloques de 16 con escala E4M3, como en Blackwell)

| Pieza | Precisión |
|---|---|
| Activaciones del forward | FP4, redondeo al más cercano (sustituye a INT8) |
| Error en el gradiente de entrada | FP4, redondeo estocástico |
| Gradiente de pesos (error y activaciones) | FP4: Hadamard fija de 16 y redondeo estocástico en el error |
| Pesos ternarios | exactos en FP4 |
| Pesos densos (A4) | FP4 en bloques de 16x16 |
| Último bloque (1 de 8), embeddings, cabeza, normas, atención | como hasta ahora |
| Maestros, AdamW | FP32 |

Va en una pieza nueva (`piezas/modelo.py`, como en el 005); no se toca `BitLinear`.

**Fase 1: filtro, 50M tokens, con los parámetros de B.** Cada brazo ternario añade una cosa al anterior.

| Brazo | Pesos | FP4 en | Ya entrenado |
|---|---|---|---|
| A | densos | nada (BF16) | 003: 3,946 (1 semilla, sin `compile`) |
| A4 | densos | activaciones y los dos gradientes | — |
| B | ternarios | nada (BF16, activaciones INT8) | 005: 4,048 (3 semillas, mismos parámetros) |
| B-F | ternarios | activaciones | — |
| B-FE | ternarios | + gradiente de entrada | — |
| B4 | ternarios | + gradiente de pesos | — |

Brazos nuevos con 2 semillas. Si B4 no pasa, la escalera dice qué producto falla.

**Fase 2: lr.** B4 con los mismos cuatro valores que tuvo B en el 003 (0,0005 / 0,001 / 0,002 / 0,004; B eligió 0,002),
y A4 con los tres de A. Si B4 falla el filtro, este barrido va antes de descartarlo. El resto de parámetros no se toca.

**Fase 3: 500M tokens**, B4 con su mejor lr (y A4 como referencia). El ruido de FP4 pesa más al final, con gradientes
pequeños: 50M no basta para concluir. B ya está: 3,448 (003, sin `compile`, evaluado en FP32; reevaluar en BF16).
Si B4 queda cerca del límite, repetir B con `compile`.

**Fase 4: velocidad**, en una GPU con FP4 (la final o una alquilada). Solo si pasa la fase 3.

**Fase 5: escala.** B y B4 a ~100M ([configs/100m.yaml](configs/100m.yaml): d_model 896, 10 capas), lote 32, una semilla,
[scripts/tanda_100m.py](scripts/tanda_100m.py). Barrido de lr a 50M y el mejor de cada brazo a 500M.
Criterio, fijado el 2026-12-28: B4 − B ≤ 0,05 nats a 500M. Son 5 tokens por parámetro (a 25M fueron 20): si pasa,
el veredicto exige repetirlo con 2.000M, que aún no está decidido.

**Tests** ([test_007_fp4.py](tests/test_007_fp4.py)): con FP4 apagado sale lo mismo que B bit a bit; el cuantizador
solo da valores de E2M1 por escala; los pesos ternarios no pierden nada; sin cuantizar, los gradientes son los de autograd.

**Métricas:** pérdida de validación final; por tipo de capa, pesos que cambian de trit y ceros (la medida del 005).
El error de cuantizar cada operando se medirá aparte, sobre los checkpoints.

## Predicciones y criterio

Fijados el 2026-12-28, antes de entrenar.

| Fase | Pasa si | Motivo |
|---|---|---|
| 1 (50M) | B4 − B ≤ 0,08 nats | filtro amplio; las semillas varían 0,02 |
| 3 (500M) | B4 − B ≤ 0,05 nats | con ~1,5x de aceleración por paso, sigue compensando en tiempo (estimación) |

Predicción: B4 pasa el filtro; la mayor parte de lo que pierda vendrá de las activaciones en FP4 (B-F), porque
BitNet las necesita normalmente en INT8; A4 pierde menos que B4.

**Fase 5, ~100M** (2026-12-29, 1 semilla, [scripts/tanda_100m.py](scripts/tanda_100m.py))

| Brazo | 50M | 500M |
|---|---|---|
| B | 3,860 | 3,227 |
| B4 | 3,878 | 3,238 |

- **B4 − B = +0,011 a 500M (límite 0,05): pasa.** La diferencia no crece al escalar (a 25M, +0,014).
- El mejor lr a este tamaño es 0,001 en los dos (a 25M, 0,002).
- Son 5 tokens por parámetro: no dice qué pasa al final de un entrenamiento largo (2.000M, sin hacer).

## Cómo reproducirlo

Usa `data/003-flips` y `tokenizers/es-16k.json`, que prepara el 003. Un brazo (ver los demás en
[configs/base.yaml](configs/base.yaml)):

```bash
scripts/lanzar.sh 007-b4 uv run slm-train experiments/007-ternario-fp4/configs/base.yaml --set model.fp4=few --tag b4
```

El paso, medido con datos aleatorios (compilado, 8 pasos): B 108 ms, B-F 113, B-FE 126, B4 y A4 170. Pico 6,5 GiB o
menos. Es el coste de **simular** FP4, no dice nada de su velocidad real.

## Resultados

2026-12-28, FP4 simulado, pérdida de validación en nats. Tanda: [scripts/tanda.py](scripts/tanda.py).

| Brazo | 50M (media de 2 semillas) | 500M (1 semilla) |
|---|---|---|
| A, denso BF16 (003) | 3,946 (1 semilla) | 3,297 |
| A4, denso FP4 | 3,983 | 3,328 |
| B, ternario BF16 (005 y 003) | 4,048 (3 semillas) | 3,448 |
| B-F | 4,050 | — |
| B-FE | 4,056 | — |
| **B4, ternario FP4** | 4,061 | 3,462 |

- **B4 − B = +0,013 a 50M (límite 0,08) y +0,014 a 500M (límite 0,05): pasa las dos.**
- El lr elegido no cambia: B4 0,002 y A4 0,001.
- A 50M, B-F, B-FE y B4 no se distinguen de B: las semillas varían más que la diferencia.
- Predicciones: acertó que B4 pasaba. Falló que las activaciones en FP4 costarían lo principal (no se ve coste) y que
  A4 perdería menos que B4: A4 pierde 0,037 / 0,031 frente a A, y B4 0,013 / 0,014 frente a B.
- El ternario sigue por detrás del denso: B4 − A4 = +0,13 a 500M (B − A = +0,15).
- Los A y B de referencia no usan `compile` (salvo B a 50M) y a 500M hay una semilla por brazo.

## Limitaciones

La revisión es una búsqueda corta: que no haya encontrado ternario con gradientes FP4 no significa que no exista.
