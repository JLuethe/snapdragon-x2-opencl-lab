#!/usr/bin/env bash
# Disposable source tree, independent builds first, then a combined lab-only test.
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")/.."
root=$(mktemp -d .lab/candidate-XXXXXX)
echo "$root"
src=$root/src
build=$root/build
mkdir "$src"
git -C .lab/upstream-check archive "$(cat submissions/base.txt)" | tar -xf - -C "$src"
apply_patch_file() { git apply --directory="$src" "$@"; }
cmake -S "$src" -B "$build" -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF -DGGML_BACKEND_DL=ON \
    -DGGML_OPENCL=ON -DOpenCL_INCLUDE_DIR="$PWD/.lab/root/usr/include" -DLLAMA_BUILD_TESTS=ON \
    -DLLAMA_BUILD_SERVER=OFF -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF >"$root/config.log" 2>&1
build_module() { cmake --build "$build" -j "${JOBS:-4}" --target ggml-opencl >"$root/$1.log" 2>&1; }
for name in discovery shuffle driver; do
    patch=$PWD/candidates/$name.patch
    apply_patch_file "$patch"
    git apply --directory="$src" --reverse --check "$patch"
    build_module "$name"
    apply_patch_file -R "$patch"
    echo "Built $name independently"
done
for name in discovery shuffle driver; do apply_patch_file "$PWD/candidates/$name.patch"; done
for name in argsort workgroups moe; do apply_patch_file "$PWD/submissions/$name/change.patch"; done
apply_patch_file --include="$src/ggml/src/ggml-opencl/cl-common.cpp" --include="$src/ggml/src/ggml-opencl/kernels/mul_mm_q4_k_f32_l4_lm.cl" "$PWD/kernels.patch"
python3 candidates/check-branches.py "$src"
build_module combined
cmake --build "$build" -j "${JOBS:-4}" --target test-backend-ops >"$root/test.log" 2>&1
systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 timeout 240 ./rusticl \
    env GGML_OPENCL_KERNEL_CACHE_DIR="/tmp/$(basename "$root")" "$build/bin/test-backend-ops" test -b GPUOpenCL \
    -o MUL_MAT,MUL_MAT_ID -p 'type_a=(q4_0|f16),type_b=f32,(m=(16|40|100),n=(1|2),|n_mats=512,n_used=10,b=0,m=256,n=1,)' \
    --output csv >"$root/ops.csv" 2>"$root/ops.log"
python3 summarize.py "$root/ops.csv"
systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 timeout 240 ./rusticl \
    env GGML_OPENCL_KERNEL_CACHE_DIR="/tmp/$(basename "$root")" "$build/bin/test-backend-ops" test -b GPUOpenCL \
    -o MUL_MAT -p 'type_a=q6_K,type_b=f32,m=(16|40|100|256|512),n=(1|2|32),' \
    --output csv >"$root/q6.csv" 2>"$root/q6.log"
python3 summarize.py "$root/q6.csv"
