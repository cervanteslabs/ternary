#!/usr/bin/env bash
# Calibración con 25k personas, ronda 1 y segunda semilla, en serie (~2 h). Un fallo no para el resto.
#   scripts/lanzar.sh 008-cola bash experiments/008-densidad-bucle/scripts/cola.sh
C=experiments/008-densidad-bucle/configs/sonda.yaml
P=experiments/008-densidad-bucle/piezas/modelo.py
D=data/008-densidad-bucle/p25k

tirada() {  # nombre [ajustes...]
  local nombre=$1; shift
  echo "=== $nombre $(date +%H:%M)"
  uv run slm-train $C --set data_dir=$D tokenizer=$D/tokenizer.json train.steps=24414 name=$nombre "$@" \
    || echo "=== FALLO $nombre"
}

L=(model.loops=2)
SIGNO=(model.loops=2 model.kind=$P:SondaSigno)
NX=(model.loops=2 model.kind=$P:SondaVentana model.x_extra=128)

tirada sonda-b2-p25k-largo train.steps=97656
tirada sonda-b2-p25k-decae train.lr_floor=0.1
tirada sonda-b4-p25k model.n_layers=4
tirada sonda-l-p25k "${L[@]}"
tirada sonda-signo-p25k "${SIGNO[@]}"
tirada sonda-nx-p25k "${NX[@]}"
tirada sonda-b2-p25k train.seed=1
tirada sonda-l-p25k "${L[@]}" train.seed=1
tirada sonda-signo-p25k "${SIGNO[@]}" train.seed=1
tirada sonda-nx-p25k "${NX[@]}" train.seed=1
echo "=== FIN $(date +%H:%M)"
