#!/usr/bin/env bash
# Responde preguntas.txt con bitnet.cpp: greedy, sin penalizaciones, formato de chat.
set -euo pipefail
exp=$(cd "$(dirname "$0")/.." && pwd)
dest=${BITNET_DIR:-$(git -C "$exp" rev-parse --show-toplevel)/../bitnet.cpp}
while read -r q; do
  echo "== $q"
  "$dest/build-clang/bin/llama-completion" -m "$dest/models/2b4t/ggml-model-i2_s.gguf" \
    -t 4 -c 2048 -n 80 -ngl 0 -dev none -no-cnv --temp 0 -sp -r "<|eot_id|>" \
    -p "User: $q<|eot_id|>Assistant: " </dev/null 2>/dev/null | sed 's/.*Assistant: //'
  echo
done < "$exp/preguntas.txt"
