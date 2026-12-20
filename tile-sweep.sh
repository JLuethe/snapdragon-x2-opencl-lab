#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .lab/gemm
cp .lab/q4reuse-src/ggml/src/ggml-opencl/kernels/mul_mm_q4_0_f32_l4_lm.cl .lab/gemm/tile.cl
python3 tile-source.py .lab/gemm/tile.cl
c++ -std=c++17 -O3 -Wall -Wextra -I.lab/root/usr/include tile-sweep.cpp -lOpenCL -o .lab/gemm/tile-sweep
./rusticl .lab/gemm/tile-sweep "$@"
