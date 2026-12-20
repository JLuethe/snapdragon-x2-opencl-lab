#!/usr/bin/env bash
# Private diagnostic modules. Leave guard and tile48 intact for matched controls.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:?tile128, q4cpu, q4fast, q4gate, q4norm, q4pack, q8match, q8both, q8sum, half-a or half-b}
case "$mode" in tile128|q4cpu|q4fast|q4gate|q4norm|q4pack|q8match|q8both|q8sum|half-a|half-b) ;; *) exit 2;; esac
tree=.lab/$mode-src
mkdir -p "$tree"
cp -a .lab/guard-src/. "$tree/"
kernel=$tree/ggml/src/ggml-opencl/kernels/mul_mm_q4_0_f32_l4_lm.cl
if [[ $mode == tile128 ]]; then
    sed -i 's/local float buf/local half buf/g; s/^#define BM 64$/#define BM 128/' "$kernel"
    host=$tree/ggml/src/ggml-opencl/ops/mul_mat.cpp
    sed -i '/cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q4_0_f32_l4_lm;/,/enqueue_ndrange_kernel/ {
        s/nth0 = 128/nth0 = 256/
        s/CEIL_DIV(ne01, 64)/CEIL_DIV(ne01, 128)/
    }' "$host"
    grep -A35 'cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q4_0_f32_l4_lm;' "$host" | grep 'CEIL_DIV(ne01, 128)'
    grep '^#define BM 128' "$kernel"
elif [[ $mode == q4cpu || $mode == q4fast || $mode == q4gate || $mode == q4norm || $mode == q4pack ]]; then
    defs=()
    if [[ $mode == q4fast || $mode == q4gate || $mode == q4norm || $mode == q4pack ]]; then
        defs=('#define TM 4' '#define TN 4' '#define PACKED 1')
        host=$tree/ggml/src/ggml-opencl/ops/mul_mat.cpp
        for affine in 0 1; do
            sed -i "/cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q4_${affine}_f32_l4_lm;/,/enqueue_ndrange_kernel/ s/nth0 = 128/nth0 = 256/" "$host"
            grep -A1 "cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q4_${affine}_f32_l4_lm;" "$host" | grep 'nth0 = 256'
        done
    fi
    for affine in 0 1; do
        { echo "#define Q4_AFFINE $affine"; printf '%s\n' "${defs[@]}"; cat q4-cpu.cl; } >"${kernel/q4_0/q4_$affine}"
    done
    if [[ $mode == q4gate || $mode == q4norm || $mode == q4pack ]]; then
        glu=$tree/ggml/src/ggml-opencl
        sed -i 's@const float silu = x0 / (1.0f + exp(-x0));@const float silu = lab_silu(x0);@' "$glu/kernels/glu.cl"
        grep -q 'lab_silu(x0)' "$glu/kernels/glu.cl"
        cat silu-neon.cl "$glu/kernels/glu.cl" >"$glu/kernels/combined.cl"
        mv "$glu/kernels/combined.cl" "$glu/kernels/glu.cl"
        sed -i 's/const std::string \& compile_opts = backend_ctx->kernel_compile_opts;/const std::string compile_opts = "-cl-std=CL3.0";/' "$glu/ops/glu.cpp"
    fi
    if [[ $mode == q4norm || $mode == q4pack ]]; then python3 install-rms.py "$glu"; fi
    if [[ $mode == q4pack ]]; then python3 install-pack.py "$glu"; fi
elif [[ $mode == q8match || $mode == q8both || $mode == q8sum ]]; then
    git apply --directory="$tree" patches/q8match.patch
    if [[ $mode == q8both || $mode == q8sum ]]; then git apply --directory="$tree" patches/"$mode".patch; fi
else
    sed -i "s/local float buf_${mode#half-}/local half buf_${mode#half-}/" "$kernel"
fi
cmake -S "$tree" -B ".lab/$mode-module" -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_BACKEND_DL=ON \
    -DGGML_OPENCL=ON -DOpenCL_INCLUDE_DIR="$PWD/.lab/root/usr/include" \
    -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF
cmake --build ".lab/$mode-module" -j6 --target ggml-opencl
