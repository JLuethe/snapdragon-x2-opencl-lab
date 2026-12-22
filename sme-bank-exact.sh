#!/bin/bash
set -euo pipefail
d=${1:?fresh absolute directory}
b=$V1/build/bin
flags=()
if [[ ${2:-} == vector ]]; then flags+=(-DX2_BANK_VECTOR); fi
mkdir "$d" "$d/module"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 75 taskset -c 0-2 uclampset -m 0 -M 340 "${@:2}"; }
run tile clang -O3 -Wall -Werror -march=armv9-a+sme -ffp-contract=off -DX2_BANK_MODULE -DX2_BANK_PACKED "${flags[@]}" -fPIC -c sme-k-bank.c -o "$d/module/panel.o"
run link env PANEL_DIR="$d/module" V1="$V1" X2_BANK_MODULE=1 python3 sme-module.py
run compile c++ -O2 -Wall -Werror -std=c++17 -I"$V1/llama.cpp/ggml/include" sme-bank-graph.cpp -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lggml -o "$d/graph"
run oracle env X2_BANK_SELECT=select X2_PACKED_BASE=1 X2_SME_TRACE=1 LD_LIBRARY_PATH="$d/module:$b" "$d/graph"
test "$(grep -c '^x2_panel ' "$d/oracle/log")" = 378
test "$(grep -c 'repack tensor' "$d/oracle/log")" = 108
awk -F, 'NR>1 && $9!=0 {exit 1} END{if(NR!=325)exit 1}' "$d/oracle/out"
run timed env X2_BANK_SELECT=select X2_PACKED_BASE=1 LD_LIBRARY_PATH="$d/module:$b" "$d/graph"
run report python3 sme-bank-graph-report.py "$d" packed
