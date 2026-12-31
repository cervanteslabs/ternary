#!/usr/bin/env bash
# B2, L y las dos llaves con 2000 exposiciones y lr decayendo: ¿capacidad o entrenamiento? (~3 h). Un fallo no para el resto.
#   scripts/lanzar.sh 008-larga bash experiments/008-densidad-bucle/scripts/cola_larga.sh
C=experiments/008-densidad-bucle/configs/sonda.yaml
P=experiments/008-densidad-bucle/piezas/modelo.py
D=data/008-densidad-bucle/p25k

tirada() {  # nombre [ajustes...]
  local nombre=$1; shift
  echo "=== $nombre $(date +%H:%M)"
  uv run slm-train $C --set data_dir=$D tokenizer=$D/tokenizer.json train.steps=97656 train.lr_floor=0.1 name=$nombre "$@" \
    || echo "=== FALLO $nombre"
}

tirada sonda-b2-p25k-larga-decae
tirada sonda-l-p25k-larga-decae model.loops=2
tirada sonda-signo-p25k-larga-decae model.loops=2 model.kind=$P:SondaSigno
tirada sonda-nx-p25k-larga-decae model.loops=2 model.kind=$P:SondaVentana model.x_extra=128
echo "=== FIN $(date +%H:%M)"
