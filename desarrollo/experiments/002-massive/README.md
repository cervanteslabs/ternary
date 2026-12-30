# 002 · MASSIVE es-ES: intención y datos de la frase

**Estado:** cerrado (26/12/2026)

## Pregunta

Con un corpus real y no generado por nosotros, ¿cuánto pierde el ternario de 5,8M frente a su gemelo normal?

## Diseño

Mismo modelo que el 001. **Datos:** [MASSIVE](https://github.com/alexa/massive) es-ES (Amazon, CC BY 4.0): 11.514 train, 2.033 validación, 2.974 test.
La respuesta es un JSON con la intención (60) y los datos de la frase (55 tipos): `{"i": intención, tipo: valor | [valores]}`.

## Predicciones y criterio

No se escribieron antes de entrenar.

## Cómo reproducirlo

```bash
uv run python experiments/002-massive/scripts/prepare_data.py
scripts/lanzar.sh 002 uv run slm-train experiments/002-massive/configs/mini.yaml --mode ternary
```

## Resultados

1 semilla, 1.000 pasos.

Los pasos (500, 1.000 o 2.000) se eligieron mirando solo validación; las diferencias entre 1.000 y 2.000 son de ruido.

| % en test | Normal (FP) | Ternario |
|---|---|---|
| JSON exacto | 38,9 | 39,0 |
| Intención | 73,0 | 72,6 |
| Exacto en frases con datos | 28,6 | 28,5 |
| JSON válido | 99,6 | 99,0 |

- Empate: con este tamaño y sin preentrenamiento, el límite no es la cuantización.
- El modelo no ha visto más español que las 11.514 frases, y la pérdida de validación sube al final: sobreajusta.

**Ojo con `eval.json`:** las cifras de la tabla salen de una copia corregida de la generación. En `src/cervanteslabs/generate.py`
la frase más larga de cada lote limita cuántos tokens puede escribir todo el lote, y en test corta un 6 % de las respuestas
(`eval.json` da, por ejemplo, 37,6 % de exacto y 94 % de JSON válido para el ternario). Pendiente de corregir en el código común.
El 001 no está afectado: sus frases son cortas.

## Limitaciones

- Una sola semilla.
- Sin preentrenar.

## Cierre (2026-12-26)

Cerrado con este empate. No se ha cambiado el código común; queda pendiente, por si se retoma:

- **Fallo en la generación** (arriba): afecta a cualquier evaluación con frases largas, no solo a este experimento.
- **Memoria** (modelo de 15,7M, batch 256, pico medido de 8,35 GiB; no hay fuga):
  - acumular 4×64 y agrupar por longitud lo deja en 2,22 GiB y unas 3 veces más rápido (sin comprobar la calidad);
  - RMSNorm y ReLU² guardan copias en FP32; evitarlas ahorra cerca de un 30 % (probado en un solo paso).
