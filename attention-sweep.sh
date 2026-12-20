#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
c++ -O3 -Wall -Wextra -I.lab/root/usr/include attention-sweep.cpp -lOpenCL -o .lab/attention-sweep
systemd-run --user --scope -q -p MemoryMax=5G -p MemorySwapMax=0 timeout 300 ./rusticl .lab/attention-sweep .lab/tile128-src/ggml/src/ggml-opencl/kernels/flash_attn_f32_f16.cl
