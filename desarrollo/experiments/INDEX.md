# Índice de experimentos

Cada experimento tiene su carpeta `NNN-nombre/`, con la estructura de [000-plantilla](000-plantilla/README.md). Para crear uno: `scripts/nuevo_experimento.sh 004-nombre`, y añadir su fila aquí.
El código común está en [src/cervanteslabs](../src/cervanteslabs). Los datos (`data/`) y entrenamientos (`runs/`) no se suben a git.

| Nº | Experimento | Pregunta | Estado |
|---|---|---|---|
| 001 | [Órdenes → JSON](001-ordenes-json/README.md) | ¿Cuánto pierde un ternario de 5,8M frente a su gemelo normal? | Primera tanda hecha: el corpus deja memorizar, hay que rehacerlo |
| 002 | [MASSIVE es-ES: intención y datos](002-massive/README.md) | ¿Y con un corpus real? | Cerrado: empate (39 % exacto); sin preentrenar |
| 003 | [Ternario sin pesos latentes](003-flips-sin-latentes/README.md) | ¿Se puede entrenar sin latentes y quedar cerca de STE? | Piloto 25M: sin latentes queda a 0,23 de STE (criterio 0,05); con el doble de tokens, a 0,19 de B. C2 (segundo momento factorizado) mejora a C pero queda a 0,15 de B a 500M: H1 no se cumple |
| 004 | [BitNet 2B4T de Microsoft en CPU](004-bitnet-cpu/README.md) | ¿Qué ocupa, qué velocidad y qué calidad da en CPU? | Cerrado: 1,4 GB y 38 tok/s con bitnet.cpp, tras corregir su activación |
| 005 | [Backward disperso en capas ternarias](005-backward-disperso/README.md) | ¿Se puede calcular el gradiente con un error disperso sin perder calidad? | Cerrado: no; con el 10 % pierde 0,73–1,00 nats |
| 006 | [Memoria y velocidad en la RTX 4070](006-memoria-4070/README.md) | ¿Qué tamaños se pueden entrenar en 12 GB, y a qué velocidad? | Medido: hasta 300M con lote 32 y 500M con lote 16; 1B no cabe |
| 007 | [Entrenamiento ternario en FP4](007-ternario-fp4/README.md) | ¿Se puede entrenar un ternario con todo el cómputo en FP4, y cuánto acelera? | Simulado: B4 pasa a 25M (+0,014) y ~100M (+0,011) a 500M; velocidad sin medir |
| 008 | [Densidad: un trit para varias cosas](008-densidad-bucle/README.md) | ¿Un ternario en bucle con llave por pasada guarda más bits de conocimiento por byte? | Cerrado: ni el bucle ni las llaves ganan a B2 (~0,27 bits/trit) |
| 009 | [Llave por idioma](009-llave-idioma/README.md) | ¿Las lenguas (es con eu o ca) se estorban en un ternario, y lo quita una llave por idioma? | Cerrado: no hay interferencia, sin llaves |
| 010 | [Baseline del golfo en ternario](010-golfo-ternario/README.md) | ¿Cuánto BPB pierde el baseline de ~100M con solo los pesos ternarios? | Cerrado: +0,073 BPB (BitNet: +0,051) |

## Modelos externos

| Modelo | De quién | Dónde está | Usado en |
|---|---|---|---|
| [BitNet b1.58 2B4T](https://huggingface.co/microsoft/bitnet-b1.58-2B-4T) (GGUF y original) | Microsoft, MIT | `../bitnet.cpp/models` (fuera del repo) | 004 |
