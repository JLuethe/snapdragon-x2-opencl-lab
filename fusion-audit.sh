#!/usr/bin/env bash
set -euo pipefail
mod="$N/fusion-audit-bin"
test "$(wc -w <"$H/local/64.ids")" = 64
bash "$H/scripts/isolated-run.sh" "$N/fusion-audit-build" 3 1 90 taskset -c 0 env X2_MODULE_DIR="$mod" python3 build-fusion.py
mkdir "$N/empty-backends"
bash "$H/scripts/isolated-run.sh" "$N/fusion-audit" 6 1 75 taskset -c 0-3 ./rusticl env \
    LAB_BACKEND_DIR="$N/empty-backends" X2_AUDIT_QKV=1 X2_FUSE_PACK=1 GGML_OPENCL_OPFILTER='ROPE|FLASH_ATTN_EXT' \
    GGML_BACKEND_PATH="$mod/libggml-opencl.so" GGML_OPENCL_KERNEL_CACHE_DIR=/tmp/cache-q4pack \
    LAB_SHORT_CONTROL=1 .lab/fanout-module/bin/control "$M" GPUOpenCL "$H/local/64.ids"
test "$(grep -c 'loaded OpenCL backend' "$N/fusion-audit/log")" = 1
grep -Fq "$mod/libggml-opencl.so" "$N/fusion-audit/log"
grep -q '^qkv,' "$N/fusion-audit/log"
