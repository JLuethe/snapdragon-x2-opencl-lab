#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
kernel=ggml/src/ggml-opencl/kernels/mul_mm_q4_k_f32_l4_lm.cl
cc -Wall -Wextra -I.lab/root/usr/include address-test.c -lOpenCL -o .lab/address-test
./rusticl .lab/address-test ".lab/stock/$kernel" ".lab/x2-src/$kernel"
