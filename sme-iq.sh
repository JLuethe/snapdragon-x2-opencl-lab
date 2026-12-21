#!/usr/bin/env bash
set -euo pipefail
d=${1:?fresh private workspace}
mkdir "$d"
b="$V1/build/bin"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 45 taskset -c 6 uclampset -m 0 -M 340 "${@:2}"; }
run compile clang -march=armv9-a+sme -O3 -ffp-contract=on -Wall -Werror sme-iq-test.c \
    -o "$d/test" -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lm
run cases env -i PATH=/usr/bin LD_LIBRARY_PATH="$b" "$d/test"
test "$(wc -l < "$d/cases/out")" = 49
run summary python3 sme-iq-report.py "$d/cases"
cat "$d/summary/out"
