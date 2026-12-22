#!/bin/bash
set -euo pipefail
d=${1:?fresh directory}
b=$V1/build/bin
mkdir "$d"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 60 taskset -c 6 uclampset -m 0 -M 340 "${@:2}"; }
run build clang -march=armv9-a+sme -O3 -ffp-contract=off -Wall -Werror sme-two-projections.c -o "$d/probe" -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lm
run timed "$d/probe"
test "$(wc -l <"$d/timed/out")" = 181
