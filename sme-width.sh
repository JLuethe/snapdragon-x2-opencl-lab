#!/usr/bin/env bash
set -euo pipefail
b="$V1/build/bin"
d=.lab/width
mkdir -p "$d"
# Two full activation stripes plus a partial final stripe.
sed 's/K=256/K=2304/;s/iter<40/iter<3/;s/elapsed\/40/elapsed\/3/;s/t<=4/t<=2/' sme-test.c >"$d/test.c"
run(){ bash probe-guard.sh taskset -c 0-1 uclampset -m 0 -M 320 "$@"; }
run clang -I. -march=armv9-a+sme -O3 -Wall -Wextra "$d/test.c" -o "$d/check" -pthread -L"$b" -Wl,-rpath,"$b" -lggml-base -lm
run env -u X2_REUSE "$d/check" >"$d/ordinary.csv"
run env X2_REUSE=1 "$d/check" >"$d/reuse.csv"
