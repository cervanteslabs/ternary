#!/usr/bin/env bash
# Lanza un comando largo como servicio de usuario de systemd: sigue corriendo aunque se
# corte la conexión, se cierre VSCode o se cierre la sesión.
#
# El comando se ejecuta desde una COPIA del código tal como está ahora (.snapshots/),
# así que puedes seguir editando el repo mientras entrena. data/ y runs/ son los de
# siempre; cualquier otro fichero que escriba el comando se queda en la copia.
#
#   scripts/lanzar.sh <nombre> <comando...>
#   scripts/lanzar.sh 001-ternario uv run slm-train <config> --mode ternary
#
#   Ver la salida:   tail -f runs/logs/<nombre>.log
#   Ver el estado:   systemctl --user status slm-<nombre>
#   Pararlo:         systemctl --user stop slm-<nombre>
set -euo pipefail
[ $# -ge 2 ] || { sed -n '2,15p' "$0"; exit 1; }
nombre=$1; shift
raiz=$(cd "$(dirname "$0")/.." && pwd)
log="$raiz/runs/logs/$nombre.log"
mkdir -p "$raiz/runs/logs" "$raiz/data" "$raiz/.snapshots"

# Copia de lo versionado más lo nuevo no ignorado, con los cambios sin commit incluidos.
copia=$(mktemp -d "$raiz/.snapshots/$(date +%Y%m%d-%H%M%S)-$nombre-XXXX")
(cd "$raiz" && git ls-files -z --cached --others --exclude-standard \
  | tar --create --null --files-from=- --ignore-failed-read) | tar --extract --directory="$copia"
ln -s "$raiz/data" "$copia/data"
ln -s "$raiz/runs" "$copia/runs"

commit=$(git -C "$raiz" rev-parse HEAD)
sucio=0; [ -z "$(git -C "$raiz" status --porcelain)" ] || sucio=1

systemd-run --user --quiet --collect --unit="slm-$nombre" \
  --working-directory="$copia" --setenv=PATH="$PATH" --setenv=PYTHONUNBUFFERED=1 \
  --setenv=PYTHONPATH="$copia/src" \
  --setenv=UV_PROJECT_ENVIRONMENT="$raiz/.venv" --setenv=UV_NO_SYNC=1 \
  --setenv=CERVANTESLABS_COMMIT="$commit" --setenv=CERVANTESLABS_DIRTY="$sucio" \
  --property=StandardOutput="append:$log" --property=StandardError="append:$log" \
  "$@"
echo "Lanzado slm-$nombre. Salida en runs/logs/$nombre.log (código: ${copia#"$raiz"/})"
