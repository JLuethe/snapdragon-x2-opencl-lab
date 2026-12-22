#!/bin/bash
set -euo pipefail
d=${1:?fresh directory}
mkdir "$d"
b="$V1/build/bin"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 40 taskset -c 0 uclampset -m 0 -M 340 "${@:2}"; }
run build clang -march=armv9-a+sme -O3 -ffp-contract=off -Wall -Werror -I"$V1/llama.cpp/ggml/src" sme-low-grid.c -o "$d/bench" -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lm
run test "$d/bench"
test "$(wc -l <"$d/test/out")" = 37
awk -F, 'NR>1 && $4!=0 {exit 1}' "$d/test/out"
