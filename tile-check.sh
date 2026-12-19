#!/usr/bin/env bash
# Alternate order so a single warm or cold run cannot decide the outcome.
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")"
model=${1:?provide 1B model}
out=.lab/tile-check
mkdir -p "$out"
systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 timeout 240 \
    ./stock-run tile128 test-backend-ops test -b GPUOpenCL -o MUL_MAT -p 'type_a=q4_0,' --output csv \
    >"$out/ops.csv" 2>"$out/ops.log"
python3 summarize.py "$out/ops.csv"
rc=0
./trace-handoff.sh "$model" tile128 .lab/document-2048.txt >"$out/trace.csv" 2>"$out/trace.log" || rc=$?
[[ $rc -le 1 && $(wc -l <"$out/trace.csv") == 18 ]]
echo "Numerical gate exit $rc"
for run in 1-tile48 2-tile128 3-tile128 4-tile48;do
    ./measure.sh "${run#*-}" "$model" "$out/$run" -p 2048 -n 0 -fa 1 -r 3
done
python3 collect.py "$out"/[1-4]-*.json >"$out/rates.csv"
