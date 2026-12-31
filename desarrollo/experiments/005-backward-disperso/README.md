# 005 · Backward disperso en capas ternarias

**Estado:** cerrado (2026-12-28): resultado negativo, dispersar con r = 0,10 degrada 0,73-1,00 nats

## Pregunta

En un modelo BitLinear entrenado con STE, ¿se puede calcular el gradiente con un error `G = ∂L/∂Y`
disperso sin que empeore la calidad de forma apreciable? Y si se puede, ¿de qué depende?

La técnica no es nueva: [meProp](https://arxiv.org/abs/1706.06197) y su
[versión unificada](https://arxiv.org/pdf/1711.06528) ya dispersan el backward en modelos densos.
Lo propio es probarlo en un LLM ternario (en dos búsquedas no apareció; no es una revisión a fondo).

## Diseño

El forward es el de siempre. En el backward de cada `BitLinear` (q, k, v, o, up, down) se aplica S a `G`
([modelo.py](piezas/modelo.py)), con `k = round(r · out)` por capa:

| `s` | S(G) |
|---|---|
| `dense` | G (control) |
| `topk_token` | los k mayores \|G\| de cada token, sin reescalar |
| `topk_unified` | k columnas según Σ_tokens \|G\|; solo se calculan esas |
| `random` | máscara Bernoulli(r), reescalada por 1/r |

`target`: `weight` (gradiente de los pesos), `input` (error que baja) o `both`. Embedding, cabeza,
normalizaciones y residual, densos.

### Runs (primera tanda)

Los números son los del diseño completo de 12; el resto (barrido de r, `random`, FP) solo si algo sobrevive.

| # | `s` | `r` | `target` |
|---|---|---|---|
| 2 | dense | — | — |
| 4 | topk_token | 0,10 | weight |
| 7 | topk_unified | 0,10 | weight |
| 12 | topk_unified | 0,10 | both |

Ternario, 3 semillas cada uno. Modelo, datos y tarea del 003 (25M, FineWeb-2 spa_Latn), 50M tokens por run,
lr 0,002 en todos.

**Métricas:** pérdida de validación final y mínima; por tipo de capa, cobertura, pesos que cambian de estado
en el paso y ceros; norma del gradiente y fracción de pasos recortados ([optim.py](piezas/optim.py)); tiempo por run.

## Predicciones y criterio

Escritas antes de lanzar (2026-12-28). "Degradación" es la diferencia de pérdida con el denso de la misma
semilla. El 2 % (0,08 nats) del borrador era demasiado laxo: a 50M, FP y ternario distan 0,09 en el 003.

| | Hipótesis | Se refuta si |
|---|---|---|
| H1 | `topk_token` r = 0,10 degrada menos de 0,03 nats | supera 0,03 en las 3 semillas |
| H4 | `topk_unified` pierde poco frente a `topk_token` | la diferencia entre ambos supera a la de `topk_token` con el denso |

**Utilidad (tiempo igual):** una variante solo sirve si degrada menos de lo que compraría su ahorro en más
tokens para el denso, unos 0,59 · log10(tiempo denso / tiempo disperso) nats (extrapolación de dos puntos
de B en el 003, muy aproximada). Si no ahorra tiempo, no sirve para acelerar.

Predicción: `topk_token` degrada poco, `topk_unified` bastante más, y ninguna ahorra tiempo.

H2 (ternario frente a FP) y H3 (top-k frente a aleatorio) quedan fuera de esta tanda.

## Cómo reproducirlo

```bash
uv run python experiments/005-backward-disperso/scripts/medir.py   # antes, con la GPU libre
scripts/lanzar.sh 005-tanda uv run python experiments/005-backward-disperso/scripts/tanda.py
```

Usa `data/003-flips` y `tokenizers/es-16k.json`, que prepara el 003. 12 runs, alrededor de 1,5 h.

## Medida previa del backward reducido

[medir.py](scripts/medir.py), RTX 4070, 2026-12-28, `topk_unified` con r = 0,10, veces más rápido que el denso:

| Capa | Gradiente de pesos | Error de entrada |
|---|---|---|
| q/k/v/o | 1,7x | 1,3x |
| up | 1,5x | 1,4x |
| down | 2,3x | 2,3x |

Sumando las multiplicaciones de un bloque: unas 1,2x con `weight` y 1,4x con `both`; el paso completo, menos.
Las columnas se puntúan con `vector_norm` L1: eligen lo mismo que `g.abs().float().sum(0)`, que creaba una copia
de G en FP32 y hacía la variante más lenta que el denso. La tanda lanzada con aquella versión se paró y se borró.

**En el paso completo no acelera** (25M, lote 32 x 512, forward + backward + optimizador, sin datos ni val):

| Variante | Paso | Frente al denso |
|---|---|---|
| dense | 320 ms | 1,00x |
| topk_token weight | 377 ms | 0,85x |
| topk_unified weight | 324 ms | 0,99x |
| topk_unified both | 314 ms | 1,02x |

Las multiplicaciones que se dispersan son una parte mínima. El paso se va sobre todo en operaciones fuera de
este experimento: cuantizar las activaciones (~120 ms), atención en FP32 (~48 ms) y la pérdida (~24 ms).

Con `train.compile: true`, que es como se lanza la tanda (pérdida del paso 0 igual): denso 109 ms; `topk_token` 0,69x,
`topk_unified` 1,04x con `weight` y 1,15x con `both`, frente al denso compilado.

## Resultados

12 runs compilados, 50M tokens. Media de 3 semillas (las del denso varían en 0,02).

| Variante (r = 0,10) | Pérdida val | Frente al denso | Tiempo por run |
|---|---|---|---|
| dense | 4,048 | — | 344 s |
| topk_unified weight | 4,777 | +0,73 | 333 s (1,03x) |
| topk_token weight | 4,891 | +0,84 | 492 s (0,70x) |
| topk_unified both | 5,047 | +1,00 | 303 s (1,14x) |

- **H1, refutada:** el límite era 0,03 nats.
- **H4, se cumple solo en la forma:** `topk_unified` no pierde frente a `topk_token`, pero ninguno sirve.
- **Utilidad, no:** con 1,14x solo compensaba degradar unos 0,03 nats.
- La predicción falló: `topk_token` degrada más que `topk_unified`. Hipótesis sin comprobar: el unificado da el
  gradiente exacto a un 10 % de las filas; el de token da a casi todas uno sesgado y Adam lo aplica entero.
  Con `topk_token`, `down` acaba con un 55 % de ceros (37 % en el denso).
- El recorte de gradiente no lo explica: actuó como mucho en el 7 % de los pasos.

**Conclusión:** no merece un kernel. De aquí queda `train.compile`, unas 3x más rápido a este tamaño.

## Limitaciones

- 50M tokens con 25M de parámetros es un filtro: lo que pase se repite a 500M (con su denso) antes de concluir.
- Ahorro máximo teórico en las multiplicaciones de cada capa (forward, gradiente de entrada y de pesos, de coste
  parecido): con r = 0,10, 1,4× en `weight` y 2,5× en `both`. El paso completo gana menos.
- Con `topk_token` y 16k tokens por lote, casi todas las filas reciben gradiente: la cobertura solo
  informa en `topk_unified` y `random`.
- Adam mueve las filas sin gradiente por momentum y el weight decay las encoge. Vigilar los ceros; si
  suben, añadir una variante sin decay en esas filas.
- Δ = media(\|W\|) depende de toda la matriz: mover unas filas cambia el umbral de las demás.
- La k es relativa a `out`: comparar por capa, no solo en global.
- El lr puede penalizar a las variantes dispersas: si quedan cerca del umbral, barrido corto de lr.
