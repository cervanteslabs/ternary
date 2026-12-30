# Resultados de la Fase 1 (`group256` QAT en `TQ2_0`)

Aquí recogemos el protocolo, los hiperparámetros exactos, las mediciones por lengua, los intervalos de confianza bootstrap y los límites abiertos de las ejecuciones de la Fase 1. Las cifras salen de los ficheros JSON generados durante la evaluación. No todas las filas se midieron sobre un GGUF: las marcadas con † tienen el BPB medido sobre el checkpoint de Hugging Face evaluado en fp32, con embeddings y cabeza en fp32, mientras que en las filas medidas sobre GGUF `llama-quantize` recuantiza `token_embd` y `output` según el tipo: `Q4_K` y `Q6_K` en `TQ2_0` y `Q4_K_M` de `baseline`, `Q2_K` y `Q6_K` en su `Q2_K`, `Q2_K` y `Q5_K` en su `IQ2_XXS`; en `Glm4Moe`, con embeddings atados, `token_embd` va en `Q6_K` salvo en `IQ2_XXS`, donde va en `Q5_K`. La comparación con `IQ2_XXS` y `Q2_K` incluye por tanto esa diferencia en embeddings y cabeza, además del método, salvo en `Glm4Moe` frente a `Q2_K`, donde ambos usan `Q6_K`. En las filas `F16`, los MiB, `pp512`, `tg128` y RSS salen del GGUF `F16`.

## Protocolo y entorno

Para que los resultados no queden distorsionados por discrepancias entre PyTorch y `llama.cpp`, en las filas medidas sobre GGUF decuantizamos los pesos del propio fichero `.gguf` y calculamos el BPB en PyTorch FP32. La calidad en el runtime de `llama.cpp`, que cuantiza las activaciones a `Q8_K`, no se ha medido. Los pesos ternarios no tienen error de decuantización (`max_abs_diff = 0,0` en 48 matrices de `baseline` y 1236 de `Glm4Moe`). El examen que utilizamos es la versión v1.2 de `parametro-golfo` con ventana fija `max_seq_len = 1000` y `prefix_token_id = 1`, y lo acompañamos del conjunto paralelo `FLORES-200` devtest en castellano, catalán, gallego y euskera como medida fuera de dominio.

Realizamos el entrenamiento QAT en una `NVIDIA GeForce RTX 2060 SUPER` de 8192 MiB de VRAM y las mediciones de velocidad en CPU en un `AMD Ryzen 7 5800XT` a 16 hilos con `llama.cpp` compilado con `GGML_NATIVE=ON`, `BUILD_SHARED_LIBS=OFF` y `GGML_AVX2=OFF` (en esta CPU Zen 3, `NATIVE` activa AVX2). Cada tabla de rendimiento sale de 5 rondas en palíndromo ABCDE-EDCBA sin calentamiento, lo que nos da 10 ejecuciones por modelo en orden directo e inverso midiendo `pp512`, `tg128` y memoria RSS pico. Las tablas recogen medianas de `pp512` y `tg128`.

Tomamos los datos de `rubenfb23/parametro-golfo-train`, en la revisión `afaac338583a34e7437504a26f2bfb12f7424285`, usando filas que no entraron en el preentrenamiento ni en el examen v1.2. Para `baseline`, con `97 638 912` parámetros, y `Glm4Moe`, con `327 890 944` totales y `44 775 424` activos, usamos esta configuración:

- `baseline` QAT 50M: filas `[500000, 550000)`, es decir `50 050 000` tokens con `seq_len = 1001` y 3125 pasos, `batch_size = 8`, `grad_accum = 2`, escala `l2_opt` con 2 iteraciones, `lr = 1e-4` con decaimiento coseno hasta `0,1`, calentamiento de LR del 5 %, rampa de cristalización `lam` hasta el 30 %, `kl_weight = 0,5`, `kl_topk = 64`, `kl_temp = 1,0`, `chunk_tokens = 256`, `adamw8bit`, AMP `fp16` y semilla `101`. Consumió 4,59 GiB de VRAM pico y 7269,2 s, equivalentes a 2 h 01 min y 6885,2 tok/s. Ajustamos 48 capas con `84 934 656` pesos y `331 776` bloques de 256, `zero_frac = 46,41 %`, 0 bloques todo a cero y 0 desbordamientos en FP16; las 25 normas quedaron en FP32 y el embedding de `12 582 912` pesos sin cuantizar durante el QAT (en el GGUF, `llama-quantize` lo pasa a `Q4_K` y la cabeza a `Q6_K`).
- `Glm4Moe` QAT 50M: filas `[958720, 1 008 720)`, es decir `50 050 000` tokens con `seq_len = 1001` y 3125 pasos, `batch_size = 4`, `grad_accum = 4`, `--grad-ckpt`, escala `absmean`, `lr = 1e-4` coseno hasta `0,1`, calentamiento de LR del 5 %, rampa de `lam` hasta el 30 %, `kl_weight = 0,5`, `kl_topk = 64`, `kl_temp = 1,0`, `chunk_tokens = 256`, `adamw8bit`, AMP `fp16` y semilla `101`. Consumió 3,99 GiB de VRAM pico y 12 888,8 s, equivalentes a 3 h 35 min y 3883,2 tok/s. Ajustamos 1236 capas con `319 291 392` pesos y `1 247 232` bloques de 256, `zero_frac = 31,13 %`, 0 bloques todo a cero y 0 desbordamientos en FP16; los 12 routers y las 49 normas los mantuvimos en FP32.

## Resultados de `baseline` (`GPTNeoX`, 97,6 M)

En la tabla siguiente podemos ver cómo evoluciona el BPB por lengua y el rendimiento en CPU para el modelo denso de referencia:

| Variante | MiB | Examen | ES | CA | GL | EU | FLORES-200 | `pp512` (tok/s) | `tg128` (tok/s) | RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `F16` (ref.) † | 211,1 | 1,1688 | 1,0491 | 1,1735 | 1,2297 | 1,3424 | 1,3708 | 4155,3 | 157,0 | 261,5 |
| `Q4_K_M` | 69,3 | 1,1715 | 1,0513 | 1,1765 | 1,2326 | 1,3458 | 1,3718 | 4425,3 | 560,7 | 158,5 |
| `imatrix Q2_K` | 46,9 | 1,2076 | 1,0804 | 1,2152 | 1,2702 | 1,3918 | 1,4185 | 4473,1 | 826,2 | 105,0 |
| `imatrix IQ2_XXS` | 35,7 | 1,2769 | 1,1371 | 1,2868 | 1,3459 | 1,4777 | 1,4858 | 4643,2 | 855,3 | 93,9 |
| `naive TQ2_0` | 38,5 | 2,9036 | 2,5402 | 3,0006 | 3,0042 | 3,4329 | 2,8726 | - | - | - |
| `PTQ l2_opt TQ2_0` † | - | 1,7870 | 1,5978 | 1,8782 | 1,8807 | 1,9805 | 1,7567 | - | - | - |
| Piloto 2M QAT † | - | 1,2665 | 1,1282 | 1,2767 | 1,3347 | 1,4647 | 1,4710 | - | - | - |
| **`50M QAT TQ2_0`** | **38,5** | **1,2115** | **1,0840** | **1,2189** | **1,2732** | **1,3973** | **1,4141** | **4874,4** | **1041,6** | **89,3** |

El fichero `baseline_qat_50m_s101-TQ2_0.gguf` queda en `38,532 MiB` con 48 tensores en `TQ2_0`, 98 en `F32`, 1 en `Q4_K` y 1 en `Q6_K`. De ese tamaño, unos 9,8 MiB son `output.weight` en `Q6_K`, copia del embedding atado que emite el tercer parche de conversión y que afecta a todas las variantes. El QAT tuvo un ensayo atípico en velocidad (`pp512` mínimo de 4367 tok/s y `tg128` mínimo de 844,8 tok/s), con desviaciones estándar de 160,6 y 63,5 tok/s.

Comparamos con bootstrap pareado de 5000 réplicas y semilla `20261228` frente a `imatrix IQ2_XXS`. El signo negativo indica que el QAT es mejor, y en las dos medidas P(Δ>0) = 1,0 para Δ = IQ2_XXS - QAT (5000/5000 réplicas; p bootstrap < 2·10⁻⁴):

- Examen: ΔBPB (QAT - IQ2_XXS) = -0,0655, IC95 [-0,0670, -0,0640].
- `FLORES-200`: ΔBPB (QAT - IQ2_XXS) = -0,0717, IC95 [-0,0736, -0,0699].
- Euskera: ΔBPB (QAT - IQ2_XXS) = -0,0803 en el examen y -0,0924 en `FLORES-200`.

Son IC sobre el muestreo del examen; con una sola semilla (`101`), la varianza entre semillas está sin estimar. Además, sin `fp16_control` esta diferencia no se puede atribuir solo al QAT, porque este ha visto 50 M de tokens de adaptación y el `imatrix` de `IQ2_XXS` usa 256 filas de calibración.

Frente a `imatrix Q2_K` de `46,9 MiB`, ΔBPB (QAT - Q2_K) = +0,0039 en el examen y -0,0044 en `FLORES-200`. El QAT ocupa un 18 % menos, marca el RSS mínimo en 89,3 MiB y en `tg128` es un 26,1 % más rápido que `imatrix Q2_K`, un 21,8 % más rápido que `IQ2_XXS` y 6,63× más rápido que `F16`.

## Resultados de `Glm4Moe` (#97, 327,9 M totales / 44,8 M activos)

En el modelo MoE el contraste es mucho más marcado porque la cuantización directa de 2 bits colapsa los expertos y el euskera:

| Variante | MiB | Examen | ES | CA | GL | EU | FLORES-200 | `pp512` (tok/s) | `tg128` (tok/s) | RSS (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `F16` (ref.) † | 626,4 | 1,0238 | 0,9210 | 1,0202 | 1,0776 | 1,1794 | 1,2399 | 6030,7 | 317,6 | 658,9 |
| `Q4_K_M` | 192,1 | 1,0294 | 0,9257 | 1,0259 | 1,0834 | 1,1864 | 1,2423 | 6928,6 | 1247,7 | 372,8 |
| `imatrix Q2_K` | 118,4 | 1,1060 | 0,9852 | 1,1065 | 1,1711 | 1,2822 | 1,3434 | 5366,2 | 1515,6 | 156,8 |
| `imatrix IQ2_XXS` | 86,2 | 1,5941 | 1,3691 | 1,6436 | 1,6693 | 1,9192 | 1,7496 | 5521,1 | 1347,5 | 124,8 |
| `naive TQ2_0` | 86,5 | 3,9178 | 3,6090 | 4,0762 | 4,0485 | 4,2461 | 3,6918 | - | - | - |
| `PTQ l2_opt TQ2_0` † | - | 3,0250 | 2,7943 | 3,0644 | 3,0770 | 3,3952 | 2,9959 | - | - | - |
| **`50M QAT TQ2_0`** | **86,5** | **1,1248** | **1,0029** | **1,1278** | **1,1894** | **1,3008** | **1,3559** | **7054,8** | **1779,8** | **119,1** |

El fichero `glm4_moe_qat_50m_s101-TQ2_0.gguf` ocupa `86,470 MiB` con 120 tensores en `TQ2_0`, 73 en `F32` y 1 en `Q6_K`, es decir, con un 0 % de fallback a `Q4_0`. En `FLORES-200` por lengua obtenemos 1,1881 en castellano, 1,4306 en catalán, 1,3870 en gallego y 1,5856 en euskera, y en `tg128` mantenemos una desviación estándar de 19,8 tok/s frente a 322,5 tok/s en `pp512`.

Frente a `naive TQ2_0`, ΔBPB (QAT - naive TQ2_0) = -2,7930 en el examen. Frente a `imatrix IQ2_XXS`, con bootstrap pareado de 5000 réplicas y semilla `20261228`, y P(Δ>0) = 1,0 para Δ = IQ2_XXS - QAT (5000/5000 réplicas; p bootstrap < 2·10⁻⁴) en las dos medidas:

- Examen: ΔBPB (QAT - IQ2_XXS) = -0,4693, IC95 [-0,4754, -0,4637].
- `FLORES-200`: ΔBPB (QAT - IQ2_XXS) = -0,3937, IC95 [-0,3980, -0,3895].
- Euskera: ΔBPB (QAT - IQ2_XXS) = -0,6183 en el examen y -0,5348 en `FLORES-200`.

Son IC sobre el muestreo del examen; con una sola semilla (`101`), la varianza entre semillas está sin estimar.

El QAT no gana en todo. Frente a su propio `F16`, el `Glm4Moe` con QAT empeora en +0,1009 BPB en el examen (de 1,0238 a 1,1248) y pasa de 1,2399 a 1,3559 en `FLORES-200`. Además, `imatrix Q2_K` supera al QAT `TQ2_0` en BPB (1,1060 frente a 1,1248 en el examen y 1,3434 frente a 1,3559 en `FLORES-200`) a costa de un 37 % más de tamaño. El QAT gana en tamaño, velocidad de `tg128` y RSS.

En CPU, `Glm4Moe` QAT `TQ2_0` es la variante medida más rápida en `tg128` y la de menor RSS: en `tg128` corre un 32,1 % más rápido que `IQ2_XXS`, un 17,4 % más rápido que `imatrix Q2_K`, un 42,6 % más rápido que `Q4_K_M` y 5,60× más rápido que `F16`, y reduce el RSS en un factor 5,53× frente a `F16`. En `pp512` la diferencia con `Q4_K_M` cae dentro del ruido (7054,8 ± 322,5 frente a 6928,6 ± 282,0 tok/s).

## Parches de conversión en `llama.cpp`

Al exportar los checkpoints de `parametro-golfo` aparecieron tres bloqueos en `conversion/` de `llama.cpp`, los cuales quedan cubiertos de forma idempotente en `scripts/patch_llama_cpp_spanislm.py`:

- `conversion/base.py`: registra la huella `ff652a93b173e4387f89f2a2681b1bf89f1ce4ba7b7247ada30b4ecd9a558259` del pretokenizador ByteLevel BPE `spanislm-16k-baseline` como “gpt-2”.
- `conversion/glm.py`: recurre a `_set_vocab_gpt2()` cuando un tokenizador BPE propio no define `[gMASK]`.
- `conversion/gptneox.py`: emite el tensor `output.weight` cuando `tie_word_embeddings` está activo, ya que el cargador C++ de `gptneox` lo espera de forma explícita.

## Límites y trabajo pendiente

Estos resultados tienen un alcance acotado que conviene dejar claro antes de sacar conclusiones más allá de lo medido:

- No son comparables 1:1 con entrenamientos ternarios desde cero en Minigolfo, porque parten de checkpoints `ck_100` ya convergidos y añaden 50 M de tokens extra de QAT.
- Se ha ejecutado una sola semilla (`101`), por lo que no se conoce aún la varianza entre semillas.
- Falta correr el control en precisión completa (`--mode fp16_control`) con las mismas 50 000 filas, el mismo optimizador y el mismo calendario de LR, para separar cuánto aporta la adaptación a esos 50 M de tokens adicionales.
- Queda pendiente probar la receta en ventana iso-FLOP (`ck_075 -> ck_100`), evaluar el enfriamiento WSD con `weight_decay = 0` en el tramo final y repetir las mejores configuraciones con 3 semillas.

## Ficheros

El código se reparte en cuatro carpetas, más este documento:

- `src/__init__.py`: definición del paquete interno.
- `src/quant_group256.py`: envoltorio STE por bloques de 256, ajuste FP16 bit a bit, `wrap_model_group256` y `unwrap_and_snap_for_export`.
- `src/distill_loss.py`: entropía cruzada y destilación Top-K KL con cola en FP32 por bloques con checkpointing.
- `src/ptq_optimal_tq2.py`: línea base de cuantización tras entrenamiento (PTQ) con búsqueda alternada de umbral óptimo L2.
- `src/train_qat.py`: entrenador secuencial sobre shards Parquet para `qat_group256`, `fp16_control` y `bf16_control`.
- `eval/export_gguf_tq2.py`: conversión de Hugging Face a GGUF F16, cálculo de `imatrix` sobre shards de entrenamiento, cuantización y comprobación contra fallbacks `Q4_0` en `TQ2_0`.
- `eval/eval_gguf_bpb.py`: evaluación de BPB del examen v1.2 y de `FLORES-200` cargando los pesos reales decuantizados desde el GGUF en FP32.
- `eval/bench_llama_abba.py`: ejecución en CPU en palíndromo ABCDE-EDCBA sin calentamiento con `llama-bench` para medir `pp512`, `tg128`, RSS pico y tamaño en disco.
- `scripts/patch_llama_cpp_spanislm.py`: parcheador idempotente para `conversion/` en `llama.cpp` con tres arreglos necesarios para `spanislm-16k-baseline`.
- `tests/test_tq2_roundtrip.py`: pruebas de ida y vuelta exacta de `block_tq2_0`, exclusión de routers y PTQ.
- `tests/test_kl_chunked.py`: pruebas de equivalencia en forward y backward de la pérdida KL por bloques.
- `tests/test_gguf_dequant_parity.py`: pruebas de paridad en la decuantización de GGUF y de permutación QKV en `GPTNeoX`.
- `EXPERIMENTS.md`: protocolo completo, hiperparámetros, resultados por lengua, intervalos bootstrap y límites de la Fase 1.

## Reproducción

La instalación y las versiones fijadas están en el [README](README.md#instalación-y-pruebas).

Primero aplicamos los tres parches necesarios en el clon local de `llama.cpp` para poder convertir checkpoints basados en `spanislm-16k-baseline`, tanto `GPTNeoX` con embeddings atados como `Glm4Moe` sin `[gMASK]`. El mismo script acepta `--check` para comprobar si ya están aplicados sin tocar ningún fichero:

```bash
python scripts/patch_llama_cpp_spanislm.py --llama-dir <ruta_llama_cpp>
python scripts/patch_llama_cpp_spanislm.py --llama-dir <ruta_llama_cpp> --check
```

Si queremos sacar primero la línea base PTQ con umbral óptimo L2 en `TQ2_0`, se ejecuta `ptq_optimal_tq2.py` sobre el checkpoint original:

```bash
python src/ptq_optimal_tq2.py \
  --model <hf_checkpoint_dir> \
  --out <ptq_out_dir>
```

Para la ejecución QAT de 50 M de tokens sobre `baseline` de `97,6 M` de parámetros partiendo de `ck_100` con escala `l2_opt` en 2 iteraciones, utilizamos este comando:

```bash
python src/train_qat.py \
  --model <baseline_ck100_dir> \
  --teacher <baseline_ck100_dir> \
  --tokenizer <baseline_ck100_dir> \
  --data-dir <parametro_golfo_train_dir> \
  --out-dir <out_baseline_qat> \
  --mode qat_group256 --scale-mode l2_opt --l2-iters 2 \
  --start-row 500000 --num-rows 50000 --seq-len 1001 \
  --batch-size 8 --grad-accum 2 --optim adamw8bit --dtype fp16 \
  --lr 1e-4 --min-lr-ratio 0.1 --warmup-frac 0.05 --lam-warmup-frac 0.30 \
  --kl-weight 0.5 --kl-topk 64 --chunk-tokens 256 \
  --seed 101 --save-every 1000 --log-every 100
```

En el caso de `Glm4Moe` `#97`, con `327,9 M` de parámetros totales y `44,8 M` activos, cambiamos a escala `absmean` y activamos `--grad-ckpt` para que quepa holgado en 8 GB de VRAM:

```bash
python src/train_qat.py \
  --model <glm4_moe_ck100_dir> \
  --teacher <glm4_moe_ck100_dir> \
  --tokenizer <glm4_moe_ck100_dir> \
  --data-dir <parametro_golfo_train_dir> \
  --out-dir <out_moe_qat> \
  --mode qat_group256 --scale-mode absmean \
  --start-row 958720 --num-rows 50000 --seq-len 1001 \
  --batch-size 4 --grad-accum 4 --grad-ckpt --optim adamw8bit --dtype fp16 \
  --lr 1e-4 --min-lr-ratio 0.1 --warmup-frac 0.05 --lam-warmup-frac 0.30 \
  --kl-weight 0.5 --kl-topk 64 --chunk-tokens 256 \
  --seed 101 --save-every 1000 --log-every 100
```

Una vez termina el entrenamiento, exportamos el checkpoint ajustado a `TQ2_0` comprobando que no haya fallbacks a `Q4_0`, medimos el BPB real sobre el examen v1.2 y `FLORES-200`, y lanzamos la comparación de velocidad en CPU, en palíndromo ABCDE-EDCBA sin calentamiento:

```bash
python eval/export_gguf_tq2.py \
  --model <out_dir>/ck_final \
  --name <nombre_modelo> \
  --out-dir <out_dir>/gguf \
  --llama-dir <ruta_llama_cpp> \
  --types TQ2_0

python eval/eval_gguf_bpb.py \
  --gguf <out_dir>/gguf/<nombre_modelo>-TQ2_0.gguf \
  --hf-config-dir <checkpoint_base_dir> \
  --repo <ruta_parametro_golfo> \
  --flores-dir <ruta_flores200> \
  --batch-size 4 \
  --out <eval_out_dir>/<nombre_modelo>_TQ2_0.json

python eval/bench_llama_abba.py \
  --llama-bench <ruta_llama_cpp>/build-cpu/bin/llama-bench \
  --models \
    F16=<ruta_f16.gguf> \
    Q4KM=<ruta_q4km.gguf> \
    Q2K=<ruta_q2k.gguf> \
    IQ2XXS=<ruta_iq2xxs.gguf> \
    QAT_TQ2=<out_dir>/gguf/<nombre_modelo>-TQ2_0.gguf \
  --threads 16 --rounds 5 \
  --out-dir <eval_out_dir>/abba
```

Para generar las líneas base de cuantización (`Q4_K_M`, `Q2_K`, `IQ2_XXS`) se puede añadir `--gen-imatrix --data-dir <parametro_golfo_train_dir>` en `eval/export_gguf_tq2.py`, usando solo filas de entrenamiento para no contaminar la evaluación.
