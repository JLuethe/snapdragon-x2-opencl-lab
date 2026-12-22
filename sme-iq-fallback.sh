#!/bin/bash
set -euo pipefail
d=${1:?fresh directory}
m=${2:?validated native directory}
test "$(cat "$m/sustained/exit")" = 0
b=$V1/build/bin
mkdir "$d"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 60 taskset -c 6-8 uclampset -m 0 -M 340 "${@:2}"; }
run compile c++ -O2 -Wall -Werror -std=c++17 -I"$V1/llama.cpp/ggml/include" sme-iq-graph.cpp -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lggml -o "$d/graph"
run fallback env LD_LIBRARY_PATH="$m/module:$b" X2_IQ_COMPARE=1 X2_IQ_SUSTAINED=1 X2_IQ_REPACK=1 X2_NL_NATIVE=1 X2_SME_TRACE=1 X2_IQ_FALLBACK=1 "$d/graph"
test "$(grep -c '^native_nl ' "$d/fallback/log")" = 14
for n in 64 96;do test "$(grep -c "^native_nl 768 $n 1536$" "$d/fallback/log")" = 7;done
test "$(wc -l < "$d/fallback/out")" = 121
