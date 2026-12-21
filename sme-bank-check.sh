#!/bin/bash
set -euo pipefail
d=${1:?fresh absolute directory}
mkdir "$d"
b=$V1/build/bin
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 45 taskset -c 6 uclampset -m 0 -M 340 "${@:2}"; }
run build clang -march=armv9-a+sme -O3 -ffp-contract=off -Wall -Werror sme-bank-test.c \
    -o "$d/test" -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lm
run cases env -i PATH=/usr/bin LD_LIBRARY_PATH="$b" "$d/test"
test "$(wc -l < "$d/cases/out")" = 65
run summary python3 sme-bank-report.py "$d/cases"
