# 003 · Ternario sin pesos latentes

**Estado:** piloto terminado (2026-12-27); C queda a 0,23 de B, no cumple el criterio

## Pregunta

¿Puede un optimizador que solo guarda el peso ternario y un acumulador int8 acercarse a STE + AdamW?
Hay trabajo previo que afirma haberlo logrado con otras reglas (sin reproducir aquí):
[DUET](https://arxiv.org/abs/2612.18371), [TTF](https://github.com/oguzeldereli/ttf-ternary),
[BitBop](https://github.com/ValerioDolci/bitbop). [TBP](https://www.alphaxiv.org/abs/2611.ternary-backpropagation-language-model-finetuningv2),
con un contador simple, queda lejos.

## Diseño

### Brazos

| | Qué es |
|---|---|
| A | Mismo modelo en coma flotante, AdamW |
| B | Ternario STE (BitNet b1.58), latentes FP32 + AdamW |
| C | Sin latentes: trits + acumulador int8 ([optim.py](piezas/optim.py)) |
| DUET | Pendiente; no entra en el piloto |

**Regla de C.** En cada paso el acumulador de cada matriz recibe `-grad / rms(grad)` y pierde 1/64 de
su valor. Cambian un nivel, como mucho, la fracción `frac` de pesos con mayor |acumulador| (y por
encima de un umbral mínimo); su acumulador vuelve a 0. `frac` sigue el mismo schedule que el lr.
La escala de cada matriz se aprende con AdamW. Arranca idéntico a B.

La fuga (1/64) y el umbral mínimo (32) no se barren en el piloto. Sin fuga el acumulador se satura.

### Modelo y datos

25M sin embeddings (512 × 8), vocabulario de 16k, FineWeb-2 spa_Latn (520M tokens de train, 5M de val),
ReLU², ventanas aleatorias de 512, lote 32.

## Predicciones y criterio

Éxito: pérdida de validación de C a menos de **0,05 nats** de STE, con los mismos datos, tokens y arquitectura.

Anotado antes de lanzar el piloto:

- A queda por delante de B (la diferencia es el coste de ser ternario).
- C queda por detrás de B por **más de 0,05**; apuesta: entre 0,1 y 0,5. Le falta el segundo momento de DUET y TTF.

| C − B en el piloto | Lectura | Siguiente paso |
|---|---|---|
| < 0,05 | Muy prometedor | Repetir con 3 semillas y más tokens |
| 0,05 – 0,3 | La idea funciona, la regla se queda corta | Hasta 2 mejoras de la regla |
| > 0,3 o C se atasca | La regla simple no basta | Pasar a DUET |

El piloto no decide H1 (una semilla) ni mide el ahorro de memoria.

## Ideas para después

- **C-Muon** (primera mejora candidata): ortogonalizar el acumulador, matriz por matriz, antes de elegir
  los flips; no añade estado por peso. Exige el control **B-Muon**, para separar el efecto de Muon del de
  quitar los latentes. No he encontrado trabajo publicado sobre Muon con pesos ternarios (una búsqueda).
- **SwiGLU** en lugar de ReLU²: la usa el artículo original de b1.58 ([2402.17764](https://arxiv.org/abs/2402.17764));
  [BitNet 2B4T](https://arxiv.org/abs/2504.12285) la cambió por ReLU². Sería un modelo nuevo, igual en todos los brazos.
- **Memoria por componente**, B frente a C, a 25M y 126M con checkpointing. Hoy C ocupa ~9 bytes por
  parámetro (trits y gradiente en FP32), no los ~3 ideales.

## Cómo reproducirlo

Piloto: finales de 500M tokens (20 por parámetro), una semilla. Barridos de 50M tokens: lr para A y B,
`flip_frac` para C (con el lr de B). **No decide el criterio de 0,05**: una sola semilla.

```bash
scripts/lanzar.sh 003-datos  uv run python experiments/003-flips-sin-latentes/scripts/prepare_data.py
scripts/lanzar.sh 003-piloto uv run python experiments/003-flips-sin-latentes/scripts/piloto.py
```

`prepare_data.py` escribe el tokenizer en la copia de `.snapshots/`: hay que copiarlo a `tokenizers/`.

## Resultados

Piloto de 25M, 500M tokens, una semilla. Pérdida en los 5M tokens de val.

| Brazo | Ajuste | Pérdida | Tiempo | Pico de memoria |
|---|---|---|---|---|
| A | lr 0,001 | 3,297 | 1,9 h | — |
| B | lr 0,002 | 3,448 | 2,7 h | 8,34 GiB |
| C | lr 0,002, `flip_frac` 0,003 | 3,681 | 2,7 h | 8,18 GiB |

- **C − B = 0,233:** fuera del criterio (0,05), en la franja "la idea funciona, la regla se queda corta".
  Las dos predicciones se cumplieron.
- La diferencia en los logs de val pasa de 0,31 (paso 3.000) a 0,24 (paso 30.000).
- C acaba con un 31 % de ceros (igual que al empezar); B, con un 44 %.
- El barrido de C se amplió con 0,01 y 0,03 con el piloto en marcha (ganaba el extremo); ganó 0,003.
- `ceros_nunca_movidos` del final de B no vale: B se reanudó hacia el paso 5.900 y `AdamWStats` no
  guarda ese estado. Iba por 0,7 % antes de parar. Las pérdidas no dependen de esto.

### Prueba extra: C con 1.000M de tokens (lanzada 2026-12-27)

¿Alcanza C, con el doble de tokens, el 3,448 de B con 500M? Mismo C salvo `train.steps=61035`
(run `fin1000-C`, servicio `003-c1000`). No cambia el criterio de H1, que es a igualdad de tokens.
El corpus tiene 520M, así que C verá datos repetidos.

Anotado antes de ver el resultado: entre 3,45 y 3,55.

**Resultado: 3,637** (5,5 h). No llega, y la predicción falló. Doblar los tokens mejora a C solo 0,044
(de 3,681 a 3,637) y queda a 0,189 de B con la mitad de tokens. Una semilla, y con datos repetidos
(1,9 pasadas por el corpus). La diferencia no se cierra solo con más tokens: hay que mejorar la regla.

## C2: segundo momento factorizado

Igual que C, pero el gradiente se divide por `sqrt(fila[i] * columna[j] / total)` (medias móviles de g²,
como en [Adafactor](https://arxiv.org/abs/1804.04235)) y se reescala a la misma rms. Cuesta un número
por fila y columna. 50M tokens: `flip_frac` 0,001 / 0,003 / 0,01 y segunda semilla de C y del mejor C2.

```bash
scripts/lanzar.sh 003-c2 uv run python experiments/003-flips-sin-latentes/scripts/c2.py
```

Criterio, fijado antes de lanzar: pasa a 500M si mejora a C (4,257) en 0,05 o más, y en más que la
diferencia entre semillas. Apuesta: mejora entre 0 y 0,1.

**Resultado a 50M (2026-12-27): pasa el criterio.** La apuesta falló por corta.

| Brazo | seed 0 | seed 1 |
|---|---|---|
| C | 4,257 | 4,282 |
| C2, `flip_frac` 0,003 | 3,965 | 3,985 |
| B (lr 0,002) | 4,035 | — |
| A (lr 0,001) | 3,946 | — |

C2 mejora a C en 0,29 (0,001: 4,033; 0,01: 4,013) y queda por delante de B en 0,06. No decide H1:
son 50M tokens, B tiene una semilla y falta separar el efecto de la escala aprendida.

### C2 a 500M (lanzado 2026-12-27)

Encadenado con "B con escala aprendida" (STE con latentes y escala aprendida, como en C2), que separa el efecto de quitar los latentes del de aprender la escala. Seed 0, lr 2e-3.

```bash
scripts/lanzar.sh 003-c500 uv run python experiments/003-flips-sin-latentes/scripts/c500.py
```

Antes de ver el resultado:
- **H1 se cumple** si C2 ≤ B + 0,05, es decir ≤ 3,50 (B = 3,448).
- Apuesta: C2 entre 3,40 y 3,52; B con escala aprendida a ±0,03 de B.

La tabla queda en `runs/003-flips-sin-latentes/c500.md` y se va rellenando según termina cada una.

**Resultado** (val completa, 1 seed):

| brazo | loss a 500M |
|---|---|
| A | 3,297 |
| B | 3,448 |
| B con escala aprendida | 3,449 |
| C2 | 3,598 |
| C | 3,681 |

- **H1 no se cumple:** C2 queda a 0,15 de B (margen 0,05). Mejora a C en 0,08.
- Aprender la escala no cambia nada: la diferencia con B no viene de ahí.
- La ventaja de C2 sobre B a 50M no se mantiene. Con el calendario de 500M, C2 va casi a la par a 25M (+0,03) y queda 0,14–0,18 por detrás desde 100M.
- Fallé la apuesta de C2 (3,40–3,52); acerté la de B con escala aprendida.

### C2: cupo y memoria, a 100M (lanzado 2026-12-28)

La distancia a B se abre entre 25M y 100M, cuando C2 agota el cupo de cambios. Tres variantes con el calendario de 500M, cortadas en el paso 6100: `flip_frac` 0,01, `flip_frac` 0,001 y `leak` 1/256.

```bash
scripts/lanzar.sh 003-c100 uv run python experiments/003-flips-sin-latentes/scripts/c100.py
```

Criterio, antes de ver el resultado: una variante merece seguirse si baja al menos 0,03 frente a C2 (4,115 en val parcial; B: 3,975). La tabla queda en `runs/003-flips-sin-latentes/c100.md`.

## Limitaciones

- Los trits se guardan en un tensor FP32 durante el entrenamiento: la memoria de 2 bits por peso es
  teórica. La memoria pico medida no refleja el ahorro.
- La escala aprendida de C no es la misma regla que la de B (falta la ablación "B con escala aprendida").
- En la GPU, con este tamaño, dos ejecuciones iguales no dan los mismos bits (atención y gradiente de
  los embeddings), así que reanudar tampoco es exacto. En CPU sí lo es (hay test). En 60 pasos la
  diferencia en pérdida de validación fue de 0,01–0,02; no se ha medido al final de un entrenamiento.
