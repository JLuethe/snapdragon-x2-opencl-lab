#!/usr/bin/env bash
# Private diagnostic modules. Leave guard and tile48 intact for matched controls.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:?specify a build variant}
# Each Q4 experiment builds on the previous one.
case "$mode" in
    q4cpu) stage=1 ;;
    q4fast) stage=2 ;;
    q4gate) stage=3 ;;
    q4norm) stage=4 ;;
    q4pack) stage=5 ;;
    q4reuse) stage=6 ;;
    q4gemv) stage=7 ;;
    q4tile) stage=8 ;;
    q4vec) stage=9 ;;
    q4exact) stage=10 ;;
    q4idle) stage=11 ;;
    q4layout|q4mixed|q4attn|q4share|q4stream) stage=12 ;;
    tile128|q8match|q8both|q8sum|half-a|half-b) stage=0 ;;
    *) exit 2 ;;
esac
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
elif (( stage >= 1 )); then
    defs=()
    if (( stage >= 2 )); then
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
    if (( stage >= 3 )); then
        glu=$tree/ggml/src/ggml-opencl
        sed -i 's@const float silu = x0 / (1.0f + exp(-x0));@const float silu = lab_silu(x0);@' "$glu/kernels/glu.cl"
        grep -q 'lab_silu(x0)' "$glu/kernels/glu.cl"
        cat silu-neon.cl "$glu/kernels/glu.cl" >"$glu/kernels/combined.cl"
        mv "$glu/kernels/combined.cl" "$glu/kernels/glu.cl"
        sed -i 's/const std::string \& compile_opts = backend_ctx->kernel_compile_opts;/const std::string compile_opts = "-cl-std=CL3.0";/' "$glu/ops/glu.cpp"
    fi
    if (( stage >= 4 )); then python3 install-rms.py "$glu"; fi
    if (( stage >= 5 )); then python3 install-pack.py "$glu"; fi
    if (( stage >= 6 )); then python3 install-reuse.py "$glu"; fi
    if (( stage >= 9 )); then
        python3 install-gemv.py "$glu" --vector
    elif (( stage >= 7 )); then
        python3 install-gemv.py "$glu"
    fi
    if (( stage >= 8 )); then python3 tile-source.py "$kernel" 32 32 2 4 0 1; fi
    if (( stage >= 10 )); then python3 install-affine.py "$glu"; fi
    if [[ $mode == q4layout ]]; then python3 install-layout.py "$glu"; fi
    if [[ $mode == q4mixed ]]; then python3 install-mixed.py "$kernel"; fi
    if [[ $mode == q4stream ]]; then python3 install-attention.py "$glu" --stream; fi
    if [[ $mode == q4attn || $mode == q4share ]]; then python3 install-attention.py "$glu"; fi
    if [[ $mode == q4share ]]; then python3 install-share.py "$glu"; fi
    if [[ $mode == q4stream ]]; then python3 install-share.py "$glu" --views; fi
    if (( stage >= 11 )); then python3 install-idle.py "$glu"; fi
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
