#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for mode in pr34503 profile; do
    tree=.lab/x2-src
    profile=OFF
    if [[ $mode == pr34503 ]]; then
        diff=.lab/34503.diff
        if [[ ! -f $diff ]]; then
            curl -fLsS https://api.github.com/repos/ggml-org/llama.cpp/pulls/34503 -H 'Accept: application/vnd.github.diff' -o "$diff"
        fi
        echo "c636d9e4041d40c762bec52d17228b94d4b5398db58766c7ea44fdbc5ed12a02  $diff" | sha256sum -c -
        tree=.lab/pr34503-src
        mkdir -p "$tree"
        cp -a .lab/x2-src/. "$tree/"
        git apply --directory="$tree" "$diff"
    else
        profile=ON
    fi
    cmake -S "$tree" -B ".lab/$mode-module" -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF \
        -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_OPENCL_PROFILING="$profile" \
        -DGGML_BACKEND_DL=ON -DGGML_OPENCL=ON -DOpenCL_INCLUDE_DIR="$PWD/.lab/root/usr/include" \
        -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF
    cmake --build ".lab/$mode-module" -j 6 --target ggml-opencl
done
