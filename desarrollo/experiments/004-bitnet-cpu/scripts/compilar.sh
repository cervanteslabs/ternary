#!/usr/bin/env bash
# Deja bitnet.cpp compilado y el GGUF de BitNet 2B4T en ../bitnet.cpp (fuera del repo).
# No instala nada en el sistema: clang se descomprime en la propia carpeta.
set -euo pipefail
dest=${BITNET_DIR:-$(git -C "$(dirname "$0")" rev-parse --show-toplevel)/../bitnet.cpp}
[ -d "$dest" ] || git clone --recursive https://github.com/microsoft/BitNet "$dest"
cd "$dest"
git checkout -q 0b341e5 && git submodule update -q --init --recursive

# Fallo de bitnet.cpp 0b341e5: calcula la FFN de BitNet con SiLU y el modelo usa ReLU².
grafo=3rdparty/llama.cpp/src/models/bitnet.cpp
sed -i 's/LLM_FFN_SILU, LLM_FFN_PAR, il);/LLM_FFN_RELU_SQR, LLM_FFN_PAR, il);/' "$grafo"
grep -q 'LLM_FFN_RELU_SQR, LLM_FFN_PAR' "$grafo"

mkdir -p toolchain/debs
(cd toolchain/debs && apt-get download clang-21 libclang-common-21-dev libclang-cpp21 llvm-21-linker-tools libllvm21)
for d in toolchain/debs/*.deb; do dpkg-deb -x "$d" toolchain/root; done
clang=$PWD/toolchain/root/usr/lib/llvm-21/bin/clang

python3 utils/codegen_tl2.py --model bitnet_b1_58-3B --BM 160,320,320 --BK 96,96,96 --bm 32,32,32
# --allow-shlib-undefined: sin él no enlaza (libggml-base usa símbolos de libggml-cpu).
cmake -B build-clang -DCMAKE_C_COMPILER="$clang" -DCMAKE_CXX_COMPILER="$clang" \
  -DCMAKE_CXX_FLAGS=--driver-mode=g++ -DCMAKE_EXE_LINKER_FLAGS=-Wl,--allow-shlib-undefined \
  -DBITNET_X86_TL2=OFF -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_EXAMPLES=ON \
  -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_SERVER=ON
cmake --build build-clang -j4 --target llama-bench llama-completion

mkdir -p models/2b4t
curl -L -C - -o models/2b4t/ggml-model-i2_s.gguf \
  https://huggingface.co/microsoft/bitnet-b1.58-2B-4T-gguf/resolve/main/ggml-model-i2_s.gguf
