#!/usr/bin/env bash
# Each prospective fix must apply to the base independently.
set -euo pipefail
cd "$(dirname "$0")"
rev=${1:-a5377922fc65d365f423e58a6999dbbfddbda2bd}
src=.lab/upstream-check
mkdir -p "$src"
if ! git -C "$src" rev-parse --is-inside-work-tree >/dev/null 2>&1 || [[ ! -d "$src/.git" ]]; then
    git init -q "$src"
fi
if ! git -C "$src" cat-file -e "$rev^{commit}" 2>/dev/null; then
    git -C "$src" fetch --depth 1 https://github.com/ggml-org/llama.cpp.git "$rev"
fi
tree=$(mktemp -d .lab/apply-XXXXXX)
git -C "$src" archive "$rev" | tar -xf - -C "$tree"
echo "Base $rev"
fixes=(patches/argsort.patch patches/uniform.patch patches/moe.patch rusticl.patch)
for patch in "${fixes[@]}"; do
    git apply --whitespace=error --check --directory="$tree" "$patch"
    echo "applies $patch"
done
git apply --directory="$tree" "${fixes[@]}"
cmake -S "$tree" -B "$tree/build" -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_BACKEND_DL=ON \
    -DGGML_OPENCL=ON -DOpenCL_INCLUDE_DIR="$PWD/.lab/root/usr/include" \
    -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF >"$tree/configure.log" 2>&1
cmake --build "$tree/build" --target ggml-opencl -j4 >"$tree/build.log" 2>&1
echo 'Combined ggml-opencl target built'
