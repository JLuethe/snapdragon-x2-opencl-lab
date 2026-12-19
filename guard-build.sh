#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .lab/guard-src
cp -a .lab/x2-src/. .lab/guard-src/
git apply --directory=.lab/guard-src patches/guard.patch
cmake -S .lab/guard-src -B .lab/guard-module -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_BACKEND_DL=ON \
    -DGGML_OPENCL=ON -DOpenCL_INCLUDE_DIR="$PWD/.lab/root/usr/include" \
    -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF
cmake --build .lab/guard-module -j4 --target ggml-opencl
