# 008 · Densidad de información: un mismo trit para varias cosas

**Estado:** cerrado (2026-12-30): ninguna llave gana al bucle sin llave, ni el bucle a B2. La fase 2 no se hizo. Línea aparte del objetivo actual (007).

## Pregunta

Con los mismos bytes, ¿guarda un ternario en bucle, con una **llave** barata en cada pasada, más bits de
conocimiento que uno sin compartir?

## Idea

Un peso reutilizado en la pasada 1 y en la 2 recibe entradas distintas, así que calcula cosas distintas.
La llave (signos, escalas, permutación o subespacio distinto por pasada) hace que cada pasada lea el mismo
peso de otra forma y reduce la interferencia entre ellas.

**Lo que no puede hacer:** superar los bits guardados. B bits dan como mucho 2^B funciones y un trit
guarda log₂3 = 1,58 bits. El alfabeto ya se usa casi entero: con un 31-50 % de ceros, 1,50-1,58 bits.
**Lo que sí:** subir el aprovechamiento (bits de conocimiento / bits guardados), que en un ternario
ronda el 25 %, y quitar la redundancia entre capas que un modelo sin compartir guarda dos veces.

## Estado del arte

Búsqueda del 2026-12-29, no exhaustiva; casi todo preprints sin reproducir.

**Capacidad**

| Trabajo | Qué mide | Cifra |
|---|---|---|
| [Physics of LMs 3.3](https://arxiv.org/abs/2404.05405) | conocimiento por parámetro (bioS) | ~2 bits/param en bf16 e int8; ~0,7 en int4 PTQ |
| [Morris et al.](https://arxiv.org/abs/2505.24832) | memorización de datos aleatorios | ~3,6 bits/param |
| [Linger and Lose](https://arxiv.org/abs/2609.32902) (≤50M, un grupo) | ternario a 25M | 0,16 bits/param con coseno, 0,41 con WSD; colapsa en la cabeza al final; LR de la cabeza ×0,1 lo sube. La perplejidad lo esconde |
| [Scaling Laws for Precision](https://arxiv.org/abs/2411.04330) | parámetros efectivos | extrapolado a 1,58 bits: ~0,45·N |
| [ParetoQ](https://arxiv.org/abs/2502.02631) | frontera tamaño-precisión | ternario, 2 y 3 bits en la frontera |
| [BITCOS](https://arxiv.org/abs/2609.16338) | ceros en 29 ternarios | hasta 51,5 % |

**Bucles**

| Trabajo | Resultado |
|---|---|
| [Ouro](https://arxiv.org/abs/2510.25741) | ~2 bits/param con y sin bucle (sin llave): mejora la manipulación, no el almacenamiento |
| [Saunshi et al.](https://arxiv.org/abs/2502.17416) | 4 capas ×6 frente a 24 sin compartir: gana en razonamiento, pierde en conocimiento y perplejidad |
| [How Much Is One Recurrence Worth?](https://arxiv.org/abs/2604.21106) | una pasada vale φ=0,46 de una capa; 0,65 con hyper-connections (residual más ancho que los pesos) |
| [Relaxed Recursive](https://arxiv.org/abs/2410.20672), [How to Loop](https://arxiv.org/abs/2610.40325) | LoRA por pasada recupera capacidad; mejor con más pasadas |
| [LoopBit](https://arxiv.org/abs/2612.15928) | núcleo ternario compartido + LoRA 16 bits por pasada, por conversión de Qwen 4B, no desde cero |
| [LoopQ](https://arxiv.org/abs/2605.16343), [Loopy](https://arxiv.org/abs/2610.05265) | en PTQ el error de cuantizar se acumula entre pasadas |
| [Dual-path](https://arxiv.org/abs/2605.30202) | ruta ancha (léxico, conocimiento) + ruta en bucle (razonamiento) |

**Superposición y llaves**

| Trabajo | Llave (coste) | Resultado | Para nosotros |
|---|---|---|---|
| [PSP, Cheung et al.](https://arxiv.org/abs/1902.05522) | ±1 por entrada de capa (O(ancho)) | 50 tareas de Permuted MNIST, 97,6 %; interferencia ~(K−1)/ancho | sobraba capacidad; sin comparar con una red por tarea de igual tamaño |
| [Piggyback](https://arxiv.org/abs/1801.06519), [SupSup](https://arxiv.org/abs/2006.14769) | máscara binaria por tarea (~1 bit/peso) | casi como una red dedicada por tarea | las llaves que funcionan cuestan O(parámetros), no O(ancho) |
| [Signing the Supermask](https://arxiv.org/abs/2201.13361), [Multi-Prize LT](https://arxiv.org/abs/2103.09377) | conservar, ocultar o invertir el signo de pesos aleatorios | iguala a FP en CIFAR/ImageNet | la información está en la elección ternaria, no en la base |
| [VeRA](https://arxiv.org/abs/2310.11454), [MoS](https://arxiv.org/abs/2410.00938) | matrices compartidas + vectores | como LoRA; MoS: compartir sin diferenciar daña | solo adaptadores |

**Compartir capas con una diferencia barata**

| Trabajo | Resultado |
|---|---|
| [MobileLLM-LS](https://arxiv.org/abs/2402.14905) | repetir cada bloque, sin llave: +0,7 % a 125M y +0,8 % a 350M (doble de cómputo) |
| [One Wide FFN](https://arxiv.org/abs/2309.01826) | una FFN compartida y más ancha gana a Transformer Big: hay redundancia entre capas |
| [MiniViT](https://arxiv.org/abs/2204.07154) | pesos compartidos + transformación ligera por bloque: Swin-B −48 % de tamaño, +1,0 % (con destilación) |
| [ResidualTransformer](https://arxiv.org/abs/2310.02489), [DeltaLLM](https://arxiv.org/abs/2501.18596), [Basis Sharing](https://arxiv.org/abs/2410.03765) | matriz o base compartida + bajo rango por capa: pierde poco |
| [Lessons on parameter sharing](https://arxiv.org/abs/2104.06022), [MoEUT](https://arxiv.org/abs/2405.16039) | a igual número de parámetros, iguala o gana ligeramente |

**Teoría**

- [Toy Models of Superposition](https://arxiv.org/abs/2209.10652); [Adler y Shavit](https://arxiv.org/abs/2409.15318):
  caben más rasgos que dimensiones, pero computar m' rasgos cuesta Ω(m' log m') parámetros.
- Recuento: B bits guardados y T pasadas con llaves de k bits dan como mucho B + T·k bits.

**Huecos:** nadie ha medido bits/param con llave, ni ternario compartido entre capas, ni un ternario en bucle
desde cero. Lo más cercano es una patente (sin leer, [US 11604973](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/11604973)):
según el fragmento del buscador, réplicas ternarias sin llave convergen a los mismos trits.

## Fallos detectados (revisión del 2026-12-29)

Cuentas sobre el bloque de [tinylm.py](../../src/cervanteslabs/models/tinylm.py) (pre-norm, sub-norm antes de o y down, relu²).

1. **Casi todas las llaves se absorben.**
   - Signos o escalas a la entrada de q/k/v/up = ganancias de la RMSNorm por pasada.
   - A la salida de o/down = una escala diagonal en el residual.
   - Misma llave en q y k: se cancela.
   - Permutar las neuronas de la FFN (o las cabezas) a la vez en up y down no cambia nada.
   - **Lo único no absorbible**:
     - el signo en la capa oculta antes de relu² (la neurona se activa en el semiespacio contrario);
     - una permutación que rompa el emparejamiento up↔down;
     - un subespacio distinto por pasada (N+X).
2. **El embedding domina los bytes y guarda hechos** (8,4M parámetros sin ternarizar, atado a la cabeza;
   ~67 Mbit frente a ~10 Mbit de trits en B2). Medir por byte total esconde el efecto.
   Hay que fijar d_model y el embedding en todos los brazos y medir por byte ternario.
3. **bioS es incompresible:** mide eficiencia de codificación, no la redundancia entre capas.
   La redundancia se prueba aparte, con pérdida en texto real.
4. **El 25 % de aprovechamiento no es propio del ternario:** bf16 aprovecha ~12,5 % (2 de 16 bits).
   Lo limita el aprendizaje por SGD, no el almacenamiento.
   Solo en ternario (1,58 bits < 3,6 que se memorizan en bf16) podría mandar el almacenamiento: hace falta un gemelo fp.
5. **En memorias asociativas lineales, unir tareas con llaves conserva la capacidad total y añade interferencia**
   ([Cheung et al.](https://arxiv.org/abs/1902.05522), [HashedNets](https://arxiv.org/abs/1504.04788)).
   Por eso se espera una ganancia cercana a 0 en memorización pura.
   Una llave aleatoria aporta 0 bits: como mucho decorrela.
6. **STE:**
   - Con llaves de signo, el gradiente de un peso compartido es Σₜ sₜ·gₜ; si las pasadas no correlan,
     crece como √T: más latentes cerca del umbral y más flips.
   - La escala por matriz es común a todas las pasadas.
   - La activación INT8 se recuantiza en cada pasada.
7. **Sonda:**
   - La capacidad es la meseta: hay que fijar ≥1000 exposiciones y barrer el número de personas.
   - Con coseno colapsa: usar WSD o LR constante, y barrer la LR por brazo.
   - El control de cómputo es el bucle sin llave, no B2.

## Diseño

Decidido el 2026-12-29. Sonda de conocimiento: personas inventadas con atributos al azar, en español
(estilo bioS). Mide capacidad: hechos al azar, sin nada que razonar ni deducir.
Métrica: bits guardados (Σ log₂(opciones) − entropía cruzada en bits) por byte ternario.

- **Modelo:** d=256, embedding **congelado** (aleatorio, el mismo en todos los brazos) y vocabulario
  propio de la sonda, pequeño. Todo lo memorizado queda en los trits.
- **Datos:** una población que desborde a todos los brazos (~50k personas, ~47 bits de atributos cada una),
  ~500 exposiciones. WSD o LR constante (con coseno el ternario colapsa).
- **Llaves:** las únicas que la red no puede imitar con sus normas (ver fallos, punto 1).

| Brazo | Bloques × pasadas | Llave |
|---|---|---|
| B2 | 2 × 1 | — |
| B4 | 4 × 1 | — (techo: pesos propios) |
| L | 2 × 2 | ninguna (control de cómputo; Ouro en ternario) |
| L+signo | 2 × 2 | signo antes de relu² en la FFN, aleatorio y fijo (0 bytes), en la pasada 2 |
| L+N+X | 2 × 2 | ventana desplazada sobre un residual más ancho |

**N+X:** el residual mide N+X solo dentro del bucle (p. ej. 256+128); fuera sigue en N.
La pasada 1 lee y escribe las dimensiones 0…N−1, y la pasada 2, con los mismos pesos, X…N+X−1.
Al salir se vuelve a N con una **proyección fija** (sin parámetros): la cabeza lee la ventana de la última pasada. X = 128.

Ninguna llave hay que indicarla en inferencia: depende solo de la pasada.

**Por rondas.** Medido (2026-12-29, 400 pasos, lote 512): 18 ms/paso B2, 29 ms B4 y L.
Con 500 exposiciones (48.828 pasos): ~15 min B2, ~24 min B4 o L.

1. **Calibración (~40 min):** B2 y B4. Velocidad real y si la población satura.
2. **Ronda 1 (~1 h más):** los 5 brazos, 1 semilla. ¿Hay señal?
3. **Ronda 2 (~2 h), solo si una llave gana a L:** 3 semillas de L y de esa llave, más su gemelo fp
   (separa límite de almacenamiento y de SGD). Diagnósticos: flips, latentes cerca del umbral, coseno
   entre los gradientes de cada pasada.

**Fase 2: conflicto de gradientes entre pasadas** (acordada el 2026-12-29, tras las rondas).
Para que una neurona haga cosas distintas en cada pasada, su peso compartido recibe Σₜ gₜ: si las pasadas
tiran en sentidos opuestos, el latente se queda en el umbral y el trit oscila.

1. Medir en L y en las llaves: coseno entre los gradientes de cada pasada, y cambios de trit por paso frente a B2.
   Ya se registra en cada entrenamiento de la sonda ([piezas/monitor.py](piezas/monitor.py), en metrics.jsonl):
   `cos_pasadas`, `opuestos_pasadas`, `cambio_neto`, `cerca_umbral`. B2 y B4 de la calibración van sin él.
2. Si se oponen y oscilan, probar primero frenar o congelar los trits que oscilan, o histéresis en el umbral
   ([Nagel et al. 2022](https://arxiv.org/abs/2203.11086)): no añade bytes, es un `quant.kind` nuevo.
   Después, si hace falta, cirugía de gradientes por pasada ([PCGrad](https://arxiv.org/abs/2001.06782)).
   No truncar el backward: baja lo que vale cada pasada (φ de 0,46 a 0,38).

Fuera de este experimento: llave por idioma en es+ca con texto real (será el 009, tras este).

## Predicciones y criterio

Anotado antes de lanzar nada.

- R = (bits_llave − bits_L) / (bits_B4 − bits_B2): qué fracción de lo que da duplicar los trits recupera
  la llave sin añadirlos. Se espera R ≈ 0 para L (Ouro).
- Sin umbral numérico: **cuenta como ganancia si bits_llave > bits_L con 3 semillas y el intervalo al 95 %
  de la diferencia no incluye el 0**; R da el tamaño.
- Esperado: N+X por encima de L+signo (memoria nueva frente a solo otra clave por neurona).

## Cómo reproducirlo

Desde la raíz del repo. La sonda la generan [prepare_data.py](scripts/prepare_data.py) y [task.py](task.py);
el embedding congelado, [piezas/modelo.py](piezas/modelo.py).

```bash
uv run python experiments/008-densidad-bucle/scripts/prepare_data.py --personas 50000
scripts/lanzar.sh 008-b2 uv run slm-train experiments/008-densidad-bucle/configs/sonda.yaml
scripts/lanzar.sh 008-b4 uv run slm-train experiments/008-densidad-bucle/configs/sonda.yaml --set model.n_layers=4 name=sonda-b4
scripts/lanzar.sh 008-l  uv run slm-train experiments/008-densidad-bucle/configs/sonda.yaml --set model.loops=2 name=sonda-l
P=experiments/008-densidad-bucle/piezas/modelo.py
scripts/lanzar.sh 008-signo uv run slm-train experiments/008-densidad-bucle/configs/sonda.yaml --set model.loops=2 model.kind=$P:SondaSigno name=sonda-signo
scripts/lanzar.sh 008-nx uv run slm-train experiments/008-densidad-bucle/configs/sonda.yaml --set model.loops=2 model.kind=$P:SondaVentana model.x_extra=128 name=sonda-nx
```

Los bits quedan en `eval.json` (`splits.sonda`).

## Resultados

Calibración (un solo brazo sin bucle, 1 semilla, 500 exposiciones por persona, lr constante):

| Brazo | Personas | Pasos | Bits totales | Bits/persona (de 45,6) | Bits/trit |
|---|---|---|---|---|---|
| B2 | 50k | 48.828 | 260k | 5,2 | 0,165 |
| B2 | 25k | 24.414 | 335k | 13,4 | 0,213 |
| B4 | 50k | 48.828 | 776k | 15,5 | 0,247 |

A igual carga (personas por trit) escala casi como se esperaba: B4 con 50k da 15,5 bits/persona y B2 con 25k, 13,4.
Pero no es la capacidad absoluta: B2 guarda más bits en total con 25k que con 50k, así que la receta de entrenamiento también limita.

**Ronda 1** ([cola.sh](scripts/cola.sh); 25k personas, 500 exposiciones, lr constante). Bits totales:

| Brazo | Semilla 0 | Semilla 1 | Media | R |
|---|---|---|---|---|
| B2 | 335k | 344k | 339k | — |
| L | 366k | 343k | 355k | — |
| L+signo | 340k | 317k | 329k | −0,07 |
| L+N+X | 340k | 348k | 344k | −0,03 |
| B4 | 728k | — | 728k | — |

Ninguna llave gana a L, y L no se distingue de B2. El coseno entre los gradientes de las dos pasadas queda en 0,00-0,10.

B2 con las mismas personas guarda 357k con lr decayendo (`lr_floor` 0,1) y 397k con 2000 exposiciones y lr constante:
a 500 exposiciones limita el entrenamiento.

**Cola larga** ([cola_larga.sh](scripts/cola_larga.sh); 25k personas, 2000 exposiciones, lr decayendo, 1 semilla):

| Brazo | Bits totales | Bits/trit | Coseno entre pasadas (último registro) |
|---|---|---|---|
| B2 | 421k | 0,268 | — |
| L | 426k | 0,271 | 0,11 |
| L+signo | 420k | 0,267 | 0,09 |
| L+N+X | 428k | 0,272 | 0,01 |

- Los cuatro empatan. Entre semillas, a 500 exposiciones, hay un ±5-7 %.
- Los pesos con gradiente opuesto entre pasadas son casi los de dos gradientes independientes
  (½ − arcsin(cos)/π; diferencia media menor que 0,01): no se ve conflicto entre pasadas.
- Al final, en los cuatro, cambia un 11 % de los trits entre registros y un 42 % de los latentes está junto al
  umbral. La oscilación no la causa el bucle.

**Decisión:** con hechos al azar no hay ganancia del bucle ni de las llaves. La llave por idioma pasa al
[009](../009-llave-idioma/README.md).

## Limitaciones

- Se mide lo aprendido con esa receta, no la capacidad: los bits aún suben al cambiar exposiciones y lr.
- La cola larga es de 1 semilla y sin B4; una ganancia de pocos puntos no queda descartada.
- Sin gemelo fp: no separa el límite del ternario del límite del entrenamiento.
