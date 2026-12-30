#!/usr/bin/env bash
# Fase 0 del 009: 6 brazos x 2 semillas (~2 h 30). Un fallo no para el resto.
#   scripts/lanzar.sh 009-fase0 bash experiments/009-llave-idioma/scripts/cola_fase0.sh
C=experiments/009-llave-idioma/configs/fase0.yaml
D=data/009-llave-idioma

tirada() {  # mezcla pasos semilla
  echo "=== $1 s$3 $(date +%H:%M)"
  uv run slm-train $C --set data_dir=$D/$1 train.steps=$2 train.seed=$3 name=f0-$1 \
    || echo "=== FALLO $1 s$3"
}

for s in 0 1; do
  tirada es+eu 6125 $s
  tirada es+ca 6125 $s
  tirada es 3063 $s
  tirada eu 3063 $s
  tirada ca 3063 $s
  tirada es2 6125 $s
done
echo "=== FIN $(date +%H:%M)"
