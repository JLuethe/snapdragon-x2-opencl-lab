#!/bin/bash
set -euo pipefail
d=${1:?fresh directory}
bash sme-iq-reuse.sh "$d"
bash "$H/scripts/isolated-run.sh" "$d/sustained" 2 1 110 taskset -c 6-8 uclampset -m 0 -M 340 env LD_LIBRARY_PATH="$d/module:$V1/build/bin" X2_IQ_COMPARE=1 X2_IQ_SUSTAINED=1 X2_SME_TRACE=1 "$d/graph"
test "$(grep -c '^reuse_' "$d/sustained/log")" = 1932
test "$(wc -l < "$d/sustained/out")" = 1921
