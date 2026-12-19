#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .lab/lab-src
cp -a .lab/x2-src/. .lab/lab-src/
git apply --directory=.lab/lab-src patches/guard.patch patches/argsort.patch
python3 lab-kernels/install.py
cmake -S .lab/lab-src -B .lab/lab-module -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_BACKEND_DL=ON \
    -DGGML_OPENCL=ON -DOpenCL_INCLUDE_DIR="$PWD/.lab/root/usr/include" \
    -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF
cmake --build .lab/lab-module -j4 --target ggml-opencl
