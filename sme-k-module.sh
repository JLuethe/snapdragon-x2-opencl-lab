#!/usr/bin/env bash
set -euo pipefail
export PANEL_DIR=.lab/kpanel X2_K_MODULE=1
export M="$H/local/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
d=$PANEL_DIR
case "$1" in
 build)
    mkdir "$d"
    bash sme-k.sh
    bash probe-guard.sh taskset -c 0 clang -march=armv9-a+sme -DX2_K_MODULE -fPIC -O3 -c sme-k.c -o "$d/panel.o"
    bash probe-guard.sh taskset -c 0 python3 sme-module.py
    LD_LIBRARY_PATH="$PWD/$d" ldd "$V1/build/bin/llama-bench" |grep -F "$PWD/$d/libggml-cpu.so.1";;
 gate) bash sme-gate.sh;;
 bench) cmp "$d/stock.ids" "$d/sme.ids"; grep '^x2_panel 12 ' "$d/sme.log"; bash sme-run.sh k-stock k-sme k-repack;;
 *) exit 2;;
esac
