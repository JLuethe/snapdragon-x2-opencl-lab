#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
src=.lab/stock/ggml
# One-line local control for the inherited scalar tail indexing in #21958.
mkdir -p .lab/tail-control-cpu
sed 's/A\[i + kk\]/A[i * K + kk]/' .lab/pr21958-cpu/simd-gemm.h >.lab/tail-control-cpu/simd-gemm.h
echo variant,m,k,n,mismatched_elements
for v in ops pr33924 pr21958 tail-control; do
    arch=armv8.6-a+fp16+i8mm+sve
    if [[ $v == ops ]]; then arch=armv8.6-a+fp16+i8mm; fi
    c++ -std=c++17 -O3 -march="$arch" -I".lab/$v-cpu" -I"$src/include" -I"$src/src" \
        -I"$src/src/ggml-cpu" gemm-check.cpp -o ".lab/check-$v"
    ".lab/check-$v" | sed "s/^/$v,/"
done
