#!/usr/bin/env bash
set -euo pipefail
b="$V1/build/bin"
run(){ bash probe-guard.sh taskset -c 0 "$@"; }
run clang -march=armv9-a+sme -O3 -Wall -Wextra sme-k.c -o .lab/sme-k -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lm
run .lab/sme-k >.lab/sme-k.csv || { tail -3 .lab/sme-k.csv;exit 1; }
test "$(wc -l <.lab/sme-k.csv)" -eq 25
cp .lab/sme-k.csv results/sme-k.csv
