#!/bin/bash
set -euo pipefail
d=${1:?fresh directory}
b=$V1/build/bin
module=${2:?validated IQ sustained directory}
test "$(cat "$module/sustained/exit")" = 0
mkdir "$d"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 110 taskset -c 6-8 uclampset -m 0 -M 340 "${@:2}"; }
mkdir "$d/module"
run tile clang -O3 -Wall -Werror -march=armv9-a+sme -ffp-contract=off -DX2_NL_REPACK_ORDER -fPIC -c sme-iq-module.c -o "$d/module/panel.o"
run link env PANEL_DIR="$d/module" V1="$V1" X2_IQ_MODULE=1 X2_NL_REPACK_ORDER=1 python3 sme-module.py
run compile c++ -O2 -Wall -Werror -std=c++17 -I"$V1/llama.cpp/ggml/include" sme-iq-graph.cpp -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lggml -o "$d/graph"
run sustained env LD_LIBRARY_PATH="$d/module:$b" X2_IQ_COMPARE=1 X2_IQ_SUSTAINED=1 X2_IQ_REPACK=1 X2_SME_TRACE=1 "$d/graph"
test "$(grep -c '^reuse_nl' "$d/sustained/log")" = 966
test "$(grep -c 'repack tensor' "$d/sustained/log")" = 12
test "$(wc -l < "$d/sustained/out")" = 961
