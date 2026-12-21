#!/usr/bin/env bash
set -euo pipefail
b="$V1/build/bin"
bash "$H/scripts/isolated-run.sh" "$N/shapes-build" 2 1 35 taskset -c 0 c++ -std=c++17 -Wall -O2 -I"$V1/llama.cpp/ggml/include" sme-shapes.cpp -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lggml -o "$N/shapes"
bash "$H/scripts/isolated-run.sh" "$N/shapes-test" 3 1 90 taskset -c 0-3 uclampset -m 0 -M 380 env LD_LIBRARY_PATH="$PWD/.lab/kpanel:$b" X2_SME_PANEL=1 "$N/shapes"
grep -q '^x2_panel 12' "$N/shapes-test/log"
