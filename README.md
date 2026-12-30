# ternary

Repositorio de CervantesLabs.

## Licencia y contribuciones

El código se publica bajo [Apache-2.0](LICENSE). Conservas los derechos sobre tus aportaciones, que se incorporan por defecto bajo la misma licencia.

Consulta [cómo contribuir](CONTRIBUTING.md) y, si usas un agente para abrir la PR, las [instrucciones para agentes](AGENTS.md).

## Group-256 QAT y TQ2_0

### Qué hace y por qué

Un modelo de lenguaje se suele guardar con 16 bits por peso. Si cada peso solo puede valer -1, 0 o +1, es decir, si es ternario, cabe en unos 2 bits, y `llama.cpp` ya tiene un formato para ello, `TQ2_0`, que agrupa los pesos en bloques de 256 con una escala por bloque. En los dos modelos que hemos probado, el `baseline` oficial y el `Glm4Moe` #97 de AlejandroLavandeira, el GGUF ocupa entre 5,5 y 7,2 veces menos que en `F16` y en CPU genera entre 5,6 y 6,6 veces más rápido.

El problema es que a un modelo ya entrenado no se le pueden redondear los pesos a ternario sin más. El `Glm4Moe` #97 del concurso pasa de 1,0238 BPB en `F16` a 3,9178 en `TQ2_0` directo, lo que en la práctica es un modelo roto.

Lo que proponemos es un ajuste fino corto, de 50 M de tokens, en el que el modelo sigue aprendiendo con los pesos ya forzados a ternario. Esos pesos usan los mismos bloques de 256 y las mismas escalas que leerá `llama.cpp`, y el modelo intenta reproducir las predicciones del original, lo que se conoce como destilación. En una gráfica de 8 GB tarda 2 h en el `baseline` y 3 h 35 min en `Glm4Moe`.

Al acabar, el checkpoint se exporta a `TQ2_0` sin error de decuantización, de modo que los pesos ternarios que lee `llama.cpp` son exactamente los que se entrenaron. Con esto el `Glm4Moe` queda en 1,1248 BPB, frente a 1,5941 con la mejor cuantización estándar de 2 bits que hemos probado, `imatrix IQ2_XXS`, y ocupa 86,5 MiB y genera 1779,8 tok/s en CPU.

Hay que tener en cuenta que no sale gratis. Sigue 0,1009 BPB por detrás de su propio `F16`, y `imatrix Q2_K`, un 37 % más grande, consigue algo menos de BPB, 1,1060. Lo que gana el QAT es tamaño y velocidad a una calidad cercana.

### Contenido

Cuantización ternaria por bloques de 256 pesos alineada con el formato `block_tq2_0` de `llama.cpp`, sin insertar capas `SubLN` en `GPTNeoXForCausalLM` ni en `Glm4MoeForCausalLM`. Incluye el entrenamiento con conciencia de cuantización (QAT) con destilación Top-K KL, el exportador a GGUF, el evaluador de BPB y la medición de velocidad en CPU. El protocolo, los resultados por lengua, los intervalos bootstrap, los comandos y los límites están en [EXPERIMENTS.md](EXPERIMENTS.md).

### Método

- Cada matriz lineal con `in_features % 256 == 0` se cuantiza en bloques de `QK_K = 256` pesos, con una escala FP32 (`absmean` o `l2_opt`) y cristalización progresiva con estimador recto STE.
- Antes de guardar el checkpoint, la escala de cada bloque se convierte a `float16` y se reconstruye `W_snap = q_g.to(float16) * alpha_fp16`, nunca en `bfloat16`. Así el paso a `TQ2_0` queda sin error de decuantización en los pesos ternarios (`max_abs_diff = 0,0`).
- El QAT excluye embeddings, cabezas de salida, routers MoE, capas con `out_features <= 64`, normas, sesgos y capas no múltiplos de 256. En el GGUF, los embeddings y la cabeza van en `Q4_K` o `Q6_K`. El BPB se calcula en PyTorch FP32 a partir del GGUF decuantizado y la calidad en el runtime de `llama.cpp` (activaciones en `Q8_K`) no se ha medido.
- La entropía cruzada y la divergencia KL sobre los `K` logits principales del profesor se calculan en FP32 por bloques de `chunk_tokens = 256`, lo que mantiene la VRAM por debajo de 5 GiB en una gráfica de 8 GB.

### Instalación y pruebas

Las versiones de Python están fijadas en `requirements.txt`. El `torch==2.14.1` usado fue la compilación CUDA `cu126`; para las pruebas basta la de CPU (`pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cpu` antes del resto).

```bash
pip install -r requirements.txt
pytest -v tests/
```

Las tres pruebas de paridad con modelos reales se saltan si no se definen las variables `PARITY_*`.

Versiones externas usadas:

- `llama.cpp`, commit `237d04487aef89b40e1b564bda5843308ac71b48` (2026-12-24). El parcheador depende de la disposición de `conversion/` de ese código.
- [`parametro-golfo`](https://github.com/RHerAle/parametro-golfo/tree/feat/diagnostico-transferencia), commit `2ecdba2a543445958ae25a6a4efee13430c07100` de la rama `feat/diagnostico-transferencia`, que parte de `main` en `23341ae`. `eval/eval_gguf_bpb.py` importa `evals/bpb_heldout/tools/diagnostico_transferencia.py`, que añade esa rama y que todavía no está en `main` de `cervanteslabs/parametro-golfo`.

`llama.cpp` se compiló así (CPU Zen 3, donde `GGML_NATIVE` activa AVX2):

```bash
cmake -B build-cpu -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DGGML_AVX2=OFF -DGGML_CUDA=OFF
cmake --build build-cpu
```

### Resultados

50 M de tokens de QAT post-entrenamiento con una sola semilla (`101`). Velocidad en un `AMD Ryzen 7 5800XT` a 16 hilos, con medianas de 10 medidas por variante en palíndromo ABCDE-EDCBA sin calentamiento:

| Modelo | Variante | Tamaño (MiB) | BPB examen | BPB FLORES-200 | `pp512` (tok/s) | `tg128` (tok/s) | RSS pico (MiB) |
|---|---|---:|---:|---:|---:|---:|---:|
| `baseline` (97,6 M) | `F16` † | 211,1 | 1,1688 | 1,3708 | 4155,3 | 157,0 | 261,5 |
| `baseline` (97,6 M) | `Q4_K_M` | 69,3 | 1,1715 | 1,3718 | 4425,3 | 560,7 | 158,5 |
| `baseline` (97,6 M) | `imatrix Q2_K` | 46,9 | 1,2076 | 1,4185 | 4473,1 | 826,2 | 105,0 |
| `baseline` (97,6 M) | `imatrix IQ2_XXS` | 35,7 | 1,2769 | 1,4858 | 4643,2 | 855,3 | 93,9 |
| `baseline` (97,6 M) | `naive TQ2_0` | 38,5 | 2,9036 | 2,8726 | - | - | - |
| `baseline` (97,6 M) | **`50M QAT TQ2_0`** | **38,5** | **1,2115** | **1,4141** | **4874,4** | **1041,6** | **89,3** |
| `Glm4Moe` (#97) | `F16` † | 626,4 | 1,0238 | 1,2399 | 6030,7 | 317,6 | 658,9 |
| `Glm4Moe` (#97) | `Q4_K_M` | 192,1 | 1,0294 | 1,2423 | 6928,6 | 1247,7 | 372,8 |
| `Glm4Moe` (#97) | `imatrix Q2_K` | 118,4 | 1,1060 | 1,3434 | 5366,2 | 1515,6 | 156,8 |
| `Glm4Moe` (#97) | `imatrix IQ2_XXS` | 86,2 | 1,5941 | 1,7496 | 5521,1 | 1347,5 | 124,8 |
| `Glm4Moe` (#97) | `naive TQ2_0` | 86,5 | 3,9178 | 3,6918 | - | - | - |
| `Glm4Moe` (#97) | **`50M QAT TQ2_0`** | **86,5** | **1,1248** | **1,3559** | **7054,8** | **1779,8** | **119,1** |

† BPB medido sobre el checkpoint de Hugging Face en fp32; tamaño, velocidad y RSS salen del GGUF `F16`. En las demás filas, `llama-quantize` recuantiza `token_embd` y `output` según el tipo (`Q4_K`/`Q6_K` en `TQ2_0`; `Q2_K` y `Q5_K` o `Q6_K` en `IQ2_XXS` y `Q2_K`), así que la comparación incluye también esa diferencia salvo en `Glm4Moe` frente a `Q2_K`, donde `token_embd` va en `Q6_K` en ambos. Detalle en EXPERIMENTS.md.

Estas ejecuciones no compiten en la clasificación general de Minigolfo, porque añaden 50 M de tokens tras el checkpoint `ck_100`. El QAT evita el colapso de `Glm4Moe` en 2 bits y permite correr a 1779,8 tok/s en `tg128` con 119,1 MiB de RSS, pero queda +0,1009 BPB por detrás de su propio `F16` (de 1,0238 a 1,1248). En `Glm4Moe`, `imatrix Q2_K` le supera en BPB a costa de un 37 % más de tamaño.

### Datos, modelos y código de terceros

- Dataset [`rubenfb23/parametro-golfo-train`](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train) (revisión `afaac338583a34e7437504a26f2bfb12f7424285`): FineWeb-2 (ODC-BY 1.0) y FineWiki (CC BY-SA 4.0 y GFDL).
- `FLORES-200` (CC BY-SA 4.0), usado en la evaluación.
- Examen BPB v1.2 de `parametro-golfo`, usado en la evaluación: boletines oficiales (BOE, DOGC, DOG y BOPV), excluidos de propiedad intelectual (art. 13 TRLPI), y artículos de Wikipedia (CC BY-SA 4.0). Atribución detallada en `evals/bpb_heldout/ATRIBUCION.md` de ese repositorio.
- Modelo base `baseline`: `rubenfb23/parametro-golfo-baseline` (revisión `c189f59ea71dba6ea6024bca417bad80d575182a`, Apache-2.0).
- Modelo base `Glm4Moe` (#97): `Champikch/minigolfo-glm4-moe-32e-normuon` (revisión `b3d49c96854177a391c4fb1b8d3054dd33753924`, Apache-2.0).
- `llama.cpp` y `ggml` (MIT): `scripts/patch_llama_cpp_spanislm.py` inserta código en `llama.cpp` y `eval/eval_gguf_bpb.py` reimplementa `dequantize_row_tq2_0` de `ggml`.
