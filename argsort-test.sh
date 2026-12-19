#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
kernel=ggml/src/ggml-opencl/kernels/argsort.cl
cc -Wall -Wextra -I.lab/root/usr/include address-test.c -lOpenCL -o .lab/argsort-test
./rusticl .lab/argsort-test ".lab/stock/$kernel" ".lab/lab-src/$kernel" --argsort
