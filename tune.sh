#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
c++ -std=c++17 -Wall -Wextra -O2 -I.lab/root/usr/include tune.cpp -lOpenCL -o .lab/tune
f=ggml/src/ggml-opencl/kernels/mul_mm_q4_0_f32_l4_lm.cl
./rusticl .lab/tune ".lab/x2-src/$f" ".lab/lab-src/$f" "$@"
