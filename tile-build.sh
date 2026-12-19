#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in tile32|tile16|tile48) mode=$1;; *) exit 2;; esac
src=.lab/$mode-src
mkdir -p "$src"
cp -a .lab/lab-src/. "$src/"
dir=ggml/src/ggml-opencl
k=$dir/kernels/mul_mm_q4_0_f32_l4_lm.cl
if [[ $mode == tile48 ]]; then
    sed "s/local float buf/local half buf/g" ".lab/x2-src/$k" >"$src/$k"
else
    sed 's/^#define TN 8$/#define TN 4/' ".lab/x2-src/$k" >"$src/$k"
    if [[ $mode == tile16 ]]; then
        sed -i 's/local float buf/local half buf/g' "$src/$k"
    fi
    sed -i '/cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q4_0_f32_l4_lm;/{n;s/nth0 = 128/nth0 = 256/;}' "$src/$dir/ops/mul_mat.cpp"
    grep -A1 'cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q4_0_f32_l4_lm;' "$src/$dir/ops/mul_mat.cpp" | grep 'nth0 = 256'
fi
cmake -S "$src" -B ".lab/$mode-module" -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_BACKEND_DL=ON \
    -DGGML_OPENCL=ON -DOpenCL_INCLUDE_DIR="$PWD/.lab/root/usr/include" \
    -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF
cmake --build ".lab/$mode-module" -j4 --target ggml-opencl
