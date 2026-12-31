#!/usr/bin/env bash
# Crea un experimento a partir de experiments/000-plantilla.
#
#   scripts/nuevo_experimento.sh 004-nombre
set -euo pipefail
[[ $# -eq 1 && $1 =~ ^[0-9]{3}-[a-z0-9-]+$ ]] || { sed -n '2,4p' "$0"; exit 1; }
exp=$1; num=${exp%%-*}
cd "$(dirname "$0")/../experiments"
[ ! -e "$exp" ] || { echo "ya existe experiments/$exp"; exit 1; }
compgen -G "$num-*" >/dev/null && { echo "el número $num ya está usado"; exit 1; }
cp -r 000-plantilla "$exp"
find "$exp" -name __pycache__ -prune -exec rm -rf {} +
mv "$exp/tests/test_000_plantilla.py" "$exp/tests/test_${num}_configs.py"
sed -i "s/000-plantilla/$exp/g; s/NNN/$num/g" "$exp/README.md" "$exp/configs/base.yaml" "$exp/scripts/prepare_data.py"
echo "Creado experiments/$exp. Falta rellenar el README y añadir su fila en experiments/INDEX.md"
