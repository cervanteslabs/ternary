# Experimento 001 · Órdenes en español → JSON

**Estado:** primera tanda terminada (26/12/2026) · **Objetivo:** aprender cómo se monta y entrena un ternario, y medir cuánto pierde frente a su gemelo normal (FP).

## Pregunta

¿Cuánto pierde un ternario de 5,8M frente a su gemelo normal (FP)?

## Diseño

### La tarea

`"despiértame a las siete y media"` → `{"i":"alarma","hora":"07:30"}`

Seis intenciones: alarma, temporizador, luz, compra, mensaje y tiempo. Una hora sin franja es la de la mañana ("a las siete" = 07:00); solo "de la tarde" y "de la noche" suman 12.

### El modelo

| | |
|---|---|
| Arquitectura | Solo decoder, tipo Llama, con SubLN y ReLU² (como BitNet) |
| Tamaño | 6 bloques, d=256, 8 cabezas, FFN 1024: **5,75M parámetros** (4,72M ternarizables) |
| Tokenizer | BPE propio de 4.000 ([es-4k.json](../../tokenizers/es-4k.json)), Wikipedia-es + órdenes de entrenamiento, dígitos sueltos |
| Cuantización | Pesos {-1,0,+1} con escala media por tensor, activaciones INT8 |
| No ternario | Embedding (atado a la salida) y normalizaciones |
| Entrenamiento | 6.000 pasos, batch 256, AdamW, LR 2e-3 con coseno, sin weight decay desde la mitad |

Todos los valores están en [configs/mini.yaml](configs/mini.yaml).

### Los datos

Generados con plantillas por [generate_data.py](scripts/generate_data.py) (semilla 0). Ninguna frase de examen está en el entrenamiento.

| Conjunto | Ejemplos | Qué mide |
|---|---|---|
| train | 60.000 | 30 % de nombres, ciudades y artículos son palabras inventadas, para forzar a copiar |
| val | 1.000 | Seguimiento del entrenamiento |
| test_1_frases | 1.000 | Frases nuevas con plantillas y valores conocidos |
| test_2_valores | 1.000 | Salas, artículos, nombres, textos y ciudades nunca vistos (solo luz, compra, mensaje y tiempo) |
| test_3_plantillas | 1.000 | Formas de pedirlo nunca vistas |
| test_4_erratas | 1.000 | Sin tildes y con una errata |

**Métrica principal:** JSON exacto. También se miden intención correcta y JSON válido.

## Predicciones y criterio

Escritas antes de ver los resultados.

1. **test_1:** los dos modelos superan el 95 % y se diferencian en menos de 3 puntos.
2. **test_2:** baja respecto a test_1, y el ternario baja más que el normal.
3. **test_3:** los dos caen mucho, por debajo del 50 %.
4. **test_4:** algo por debajo de test_1.

Si en test_1 y test_2 los dos rozan el 100 %, la tarea es demasiado fácil para ver la diferencia con este tamaño, y el siguiente paso es un modelo más pequeño (nano).

## Cómo reproducirlo

Desde la raíz del repo:

```bash
uv sync
uv run python experiments/001-ordenes-json/scripts/generate_data.py
uv run python -m cervanteslabs.train_tokenizer --jsonl data/001-ordenes-json/train.jsonl   # solo para rehacer el tokenizer
uv run slm-train experiments/001-ordenes-json/configs/mini.yaml --mode ternary
uv run slm-train experiments/001-ordenes-json/configs/mini.yaml --mode fp
uv run slm-report runs/001-ordenes-json
uv run slm-chat runs/001-ordenes-json/mini-ternary-s0 "apaga la luz del salón"
```

Para entrenamientos, lanzarlos con [scripts/lanzar.sh](../../scripts/lanzar.sh) para que no dependan de la conexión:

```bash
scripts/lanzar.sh 001-ternario uv run slm-train experiments/001-ordenes-json/configs/mini.yaml --mode ternary
```

Cada run queda en `runs/001-ordenes-json/<nombre>/`: config, métricas, checkpoint, tokenizer, `eval.json` y ejemplos fallados (`errores_*.jsonl`). Si el nombre ya existe, se añade `-2`, `-3`...

La puntuación por JSON está en [task.py](task.py). Los resultados de abajo se obtuvieron antes de reestructurar el código; con el código actual, reevaluar los dos checkpoints da los mismos números.

## Resultados

Una semilla, 6.000 pasos, % de JSON exacto.

| Modelo | MB | test_1 frases | test_2 valores | test_3 plantillas | test_4 erratas | Entrenamiento |
|---|---|---|---|---|---|---|
| Normal (FP) | 11,5 (FP16) | 100,0 | 15,8 | 40,8 | 61,2 | 3,8 min |
| Ternario | 2,2 (teórico) | 100,0 | 14,9 | 26,6 | 58,8 | 5,5 min |

### Predicciones frente a resultados

| Predicción | Resultado |
|---|---|
| 1. test_1 > 95 % y casi sin diferencia | Acertada: 100 % los dos. La tarea conocida es demasiado fácil para separarlos |
| 2. test_2 baja, y más el ternario | Bajan muchísimo más de lo esperado, los dos por igual (0,9 puntos) |
| 3. test_3 < 50 % | Acertada. Es donde más se separan: 14 puntos a favor del normal |
| 4. test_4 algo por debajo de test_1 | Fallada: cae a ~60 % en los dos |

### Qué ha fallado: no aprenden a copiar

- En test_2, los campos cerrados van bien (`dia` 99–100 %, `estado` 92–95 %) y los que hay que copiar van mal: sala 12 % / 0 %, artículo 22 % / 25 %, ciudad 31 % / 35 %, nombre y texto del mensaje 0 % (normal / ternario).
- Ejemplo (normal): "dile a Lucía que he aprobado el examen" devuelve `a: "Tucía"`, `texto: "he perdido el tren"`.
- **Causa probable (sin comprobar):** el corpus permite memorizar. Solo hay 20 textos de mensaje y 11 salas, sin versiones inventadas, y el 70 % de nombres, artículos y ciudades sale de listas cortas.
- Por tanto, **test_2 todavía no sirve para comparar ternario y normal**.

test_3 solo tiene dos plantillas nuevas por intención, así que su diferencia de 14 puntos es orientativa: hacen falta más plantillas y varias semillas.

## Limitaciones

- Lenguaje de plantillas, mucho más pobre que el real. Una buena nota aquí no significa que entienda órdenes de personas.
- Una sola semilla: diferencias de uno o dos puntos pueden ser ruido.
- El modo `transition` (normal → ternario) está implementado pero no forma parte de esta primera tanda.
