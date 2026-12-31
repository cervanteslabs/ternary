# CervantesLabs · Ternary

Línea de trabajo para entrenar un **SLM ternario (BitNet b1.58, pesos en {-1, 0, +1}) nativo en español**, de ~1B de parámetros, que se pueda usar en CPU sin GPU: portátiles viejos, Raspberry Pi y móviles de gama baja.

## Por qué esta línea

Un modelo denso de 1B en español, entrenado con 40B–200B tokens, compite en un nicho ya lleno (Qwen3-0.6B/1.7B, Salamandra-2B, Gemma, Llama 3.2-1B). En cambio, que sepamos no hay ningún 1B ternario **nativo en español** y open source. Con 1,58 bits por peso, los pesos ocupan unos 200–350 MB, aunque el tamaño final depende mucho del vocabulario.

El riesgo principal es que, en tamaños pequeños, los ternarios **rinden peor** que los densos con el mismo número de parámetros. La literatura apunta a que la diferencia se reduce a partir de unos 3–4B parámetros. Esta línea existe para medir esa diferencia en español, intentar reducirla y decidir con datos si merece la pena.

## Mapa del repo

| Ruta | Qué hay |
|---|---|
| [experiments/INDEX.md](experiments/INDEX.md) | Lista de experimentos y su estado |
| [src/cervanteslabs](src/cervanteslabs) | Librería común: modelos, cuantización, tareas, entrenamiento |
| [tokenizers](tokenizers) | Tokenizers entrenados |
| [tests](tests) | `uv run pytest` |

## Decisiones abiertas (bloquean el diseño)

1. **Estrella polar del proyecto**: ¿"poner España en el mapa" (máxima calidad en benchmarks) o "democratizar" (máxima calidad **por byte y por vatio** en hardware barato)? Para la línea ternaria proponemos la segunda. Cambia la métrica principal, los modelos de referencia y el hardware de evaluación.
2. **Con qué nos comparamos**: con un denso de 1B en FP16 no, sino con **densos pequeños cuantizados a 4 bits** (Qwen3-0.6B Q4_K_M, Salamandra-2B Q4…), que ocupan una cantidad de RAM parecida.
3. **Ternario desde cero o transición FP16 → ternario**: hay indicios de que el segundo camino es mejor. Hay que comprobarlo con nuestros propios experimentos antes de gastar cómputo en el modelo de 1B.
4. **Ámbito lingüístico**: ¿solo español, o también catalán, euskera y gallego? ¿Qué variantes (España y LATAM)?
5. **Formato de inferencia de destino** (bitnet.cpp I2_S/TL1/TL2, llama.cpp TQ1_0/TQ2_0). Condiciona la arquitectura **antes** de entrenar.

## Estado

- [ ] Acordar la estrella polar y la hipótesis principal
- [ ] Leer los papers del bloque A y B
- [ ] Montar la escalera de ablaciones FP16 frente a ternario en la 4070
- [ ] Informe con la curva de diferencia propia en español → decidir si se entrena el 1B (go/no-go)
