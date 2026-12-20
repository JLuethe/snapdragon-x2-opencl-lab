#!/usr/bin/env bash
# Build on a clean snapshot. No device access until the separate smoke check.
set -euo pipefail
cd "$(dirname "$0")"
rev=a1b437e1217a3452d2dcfd073f135da3ca791fa6
repo=.lab/upstream-check
out=.lab/opencl-$rev
mkdir -p "$out"
if ! git -C "$repo" cat-file -e "$rev^{commit}" 2>/dev/null; then
    git -C "$repo" fetch --no-tags --depth 1 https://github.com/ggml-org/llama.cpp.git "$rev"
fi
for variant in stock portable; do
    src="$out/$variant"
    if [[ ! -e "$src.ready" ]]; then
        mkdir -p "$src"
        git -C "$repo" archive "$rev" | tar -xC "$src"
        if [[ $variant == portable ]]; then
            for p in candidates/{discovery,shuffle,driver}.patch submissions/{argsort,workgroups,moe}/change.patch; do
                git apply --directory="$src" "$p"
            done
            git apply --directory="$src" --include="$src/ggml/src/ggml-opencl/cl-common.cpp" \
                --include="$src/ggml/src/ggml-opencl/kernels/mul_mm_q4_k_f32_l4_lm.cl" kernels.patch
            python3 candidates/check-branches.py "$src"
        fi
        touch "$src.ready"
    fi
    cmake -S "$src" -B "$src-build" -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF -DGGML_BACKEND_DL=ON \
        -DGGML_OPENCL=ON -DOpenCL_INCLUDE_DIR="$PWD/.lab/root/usr/include" -DLLAMA_BUILD_TESTS=ON \
        -DLLAMA_BUILD_SERVER=OFF -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF
    cmake --build "$src-build" -j2 --target ggml-opencl
    sha256sum "$src-build/bin/libggml-opencl.so"
done
