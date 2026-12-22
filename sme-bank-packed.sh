#!/bin/bash
set -euo pipefail
d=${1:?fresh absolute directory}
bash sme-bank-graph.sh "$d" select
b="$V1/build/bin"
bash "$H/scripts/isolated-run.sh" "$d/packed" 2 1 75 taskset -c 0-2 uclampset -m 0 -M 340 env X2_BANK_SELECT=select X2_PACKED_BASE=1 LD_LIBRARY_PATH="$d/module:$b" "$d/graph"
test "$(wc -l < "$d/packed/out")" = 325
test "$(grep -c 'repack tensor' "$d/packed/log")" = 108
