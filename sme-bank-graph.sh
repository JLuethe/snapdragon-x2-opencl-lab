#!/bin/bash
set -euo pipefail
d=${1:?fresh absolute directory}
b=$V1/build/bin
policy=${2:-}
[[ -z $policy || $policy == select ]]
mkdir "$d" "$d/module"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 75 taskset -c 0-2 uclampset -m 0 -M 340 "${@:2}"; }
run tile clang -O3 -Wall -Werror -march=armv9-a+sme -ffp-contract=off -DX2_BANK_MODULE -fPIC -c sme-k-bank.c -o "$d/module/panel.o"
run link env X2_BANK_SELECT="$policy" PANEL_DIR="$d/module" V1="$V1" X2_BANK_MODULE=1 python3 sme-module.py
run compile c++ -O2 -Wall -Werror -std=c++17 -I"$V1/llama.cpp/ggml/include" sme-bank-graph.cpp -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lggml -o "$d/graph"
run oracle env X2_BANK_SELECT="$policy" LD_LIBRARY_PATH="$d/module:$b" X2_SME_TRACE=1 "$d/graph"
test "$(wc -l < "$d/oracle/out")" = 721
test "$(grep -c '^x2_panel ' "$d/oracle/log")" = "$([[ $policy == select ]] && echo 189 || echo 378)"
run timed env X2_BANK_SELECT="$policy" LD_LIBRARY_PATH="$d/module:$b" "$d/graph"
test "$(wc -l < "$d/timed/out")" = 721
run report python3 sme-bank-graph-report.py "$d" "$policy"
