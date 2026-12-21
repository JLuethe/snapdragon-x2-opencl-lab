#!/bin/bash
set -euo pipefail
d=${1:?fresh absolute directory}
b=$V1/build/bin
mkdir "$d" "$d/module"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 75 taskset -c 0-2 uclampset -m 0 -M 340 "${@:2}"; }
run tile clang -O3 -Wall -Werror -march=armv9-a+sme -ffp-contract=on -fPIC -c sme-iq-module.c -o "$d/module/panel.o"
run link env PANEL_DIR="$d/module" V1="$V1" X2_IQ_MODULE=1 python3 sme-module.py
run compile c++ -O2 -Wall -Werror -std=c++17 -I"$V1/llama.cpp/ggml/include" sme-iq-graph.cpp -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lggml -o "$d/graph"
run compare env LD_LIBRARY_PATH="$d/module:$b" X2_SME_TRACE=1 "$d/graph"
test "$(wc -l < "$d/compare/out")" = 281
test "$(grep -c '^x2_panel ' "$d/compare/log")" = 160
run report python3 sme-iq-graph-report.py "$d"
