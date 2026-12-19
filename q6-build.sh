#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .lab/q6-rows-src
cp -a .lab/x2-src/. .lab/q6-rows-src/
git apply --directory=.lab/q6-rows-src patches/q6-rows.patch
cmake -S .lab/q6-rows-src -B .lab/q6-rows-module -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_BACKEND_DL=ON \
    -DGGML_OPENCL=ON -DOpenCL_INCLUDE_DIR="$PWD/.lab/root/usr/include" \
    -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF
cmake --build .lab/q6-rows-module -j3 --target ggml-opencl
