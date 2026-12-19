#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
rev=5ceda6dfc410503d493fb303e9ddb72e0b4ef6f5
src=.lab/stock
jobs=${JOBS:-8}
[[ -r .lab/root/usr/include/CL/cl.h ]] || { echo "Run ./setup.sh --runtime-only first" >&2; exit 1; }
if [[ ! -d $src/.git ]]; then
    git init "$src"
    git -C "$src" fetch --depth 1 https://github.com/ggml-org/llama.cpp "$rev"
    git -C "$src" checkout --detach FETCH_HEAD
fi
[[ $(git -C "$src" rev-parse HEAD) == "$rev" && -z $(git -C "$src" status --porcelain) ]] ||
    { echo "Expected a clean llama.cpp at $rev" >&2; exit 1; }
base=(-DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=ON -DGGML_OPENMP=OFF
      -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF)
cmake -S "$src" -B .lab/host "${base[@]}" -DGGML_OPENCL=OFF -DLLAMA_BUILD_TESTS=ON
cmake --build .lab/host -j "$jobs" --target llama-bench llama-completion test-backend-ops
for variant in upstream x2; do
    tree=.lab/stock
    if [[ $variant == x2 ]]; then
        tree=.lab/x2-src
        mkdir -p "$tree"
        git -C .lab/stock archive HEAD | tar -x -C "$tree"
        git apply --directory="$tree" --include="$tree/ggml/src/ggml-opencl/*" rusticl.patch kernels.patch patches/uniform.patch patches/moe.patch
        grep -q LAB_RUSTICL "$tree/ggml/src/ggml-opencl/cl-common.cpp"
        cmp "$src/examples/simple/simple.cpp" "$tree/examples/simple/simple.cpp"
    fi
    cmake -S "$tree" -B ".lab/$variant-module" "${base[@]}" \
        -DGGML_BACKEND_DL=ON -DGGML_OPENCL=ON -DOpenCL_INCLUDE_DIR="$PWD/.lab/root/usr/include" \
        -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF
    cmake --build ".lab/$variant-module" -j "${JOBS:-8}" --target ggml-opencl
done
