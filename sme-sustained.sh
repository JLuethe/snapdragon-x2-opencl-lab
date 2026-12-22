#!/bin/bash
set -euo pipefail
d=${1:?fresh directory}
b=$V1/build/bin
module=${2:?validated direct input directory}
test "$(cat "$module/report/exit")" = 0
mkdir "$d"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 100 taskset -c 6-9 uclampset -m 0 -M 340 "${@:2}"; }
run compile c++ -O2 -Wall -Werror -std=c++17 -I"$V1/llama.cpp/ggml/include" sme-bank-graph.cpp -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lggml -o "$d/graph"
run timed env X2_SUSTAINED=1 X2_BANK_WIDE=1 X2_PACKED_BASE=1 X2_SME_TRACE=1 LD_LIBRARY_PATH="$module/module:$b" "$d/graph"
test "$(grep -c '^x2_panel ' "$d/timed/log")" = 1155
test "$(grep -c 'repack tensor' "$d/timed/log")" = 6
awk -F, 'NR>1 && $9!=0 {exit 1} END{if(NR!=1153)exit 1}' "$d/timed/out"
