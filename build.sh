#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
cmake -S .lab/llama -B .lab/build -DCMAKE_BUILD_TYPE=Release \
  -DGGML_OPENCL=ON -DOpenCL_INCLUDE_DIR="$PWD/.lab/root/usr/include" \
  -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF \
  -DGGML_OPENMP=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build .lab/build -j 10 --target llama-bench llama-simple
