#!/bin/bash
set -euo pipefail
d=${1:?fresh directory}
bash sme-iq-graph.sh "$d"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 75 taskset -c 0-2 uclampset -m 0 -M 340 env LD_LIBRARY_PATH="$d/module:$V1/build/bin" X2_IQ_COMPARE=1 "${@:2}" "$d/graph"; }
run oracle X2_SME_TRACE=1
test "$(grep -c '^reuse_xs ' "$d/oracle/log")" = 132
run paired X2_IQ_PAIR=1
test "$(wc -l < "$d/paired/out")" = 121
run edges X2_IQ_COMPARE= X2_IQ_EDGES=1 X2_SME_TRACE=1
bash "$H/scripts/isolated-run.sh" "$d/summary" 2 1 30 taskset -c 0 python3 sme-iq-reuse-report.py "$d"
