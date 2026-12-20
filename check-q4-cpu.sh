#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
c++ -std=c++17 -O2 -Wall -Wextra -I.lab/root/usr/include check-q4-cpu.cpp \
    .lab/ops-cpu/bin/libggml-cpu.so.1 -L.lab/host/bin -lggml-base -lOpenCL -o .lab/check-q4-cpu
LD_LIBRARY_PATH="$PWD/.lab/ops-cpu/bin:$PWD/.lab/host/bin" ./rusticl .lab/check-q4-cpu
