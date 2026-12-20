#!/usr/bin/env bash
# Three 2K histories, exact CPU round trips and strict device NMSE + greedy token checks.
set -euo pipefail
cd "$(dirname "$0")"
model=$(realpath "${1:?provide the Llama 3.2 1B Q4_0 model}")
mode=${2:-tile128}
layers=${3:-17}
[[ $mode == tile128 || $mode == q8sum || $mode == q8both || $mode == q8match ]]
[[ $layers =~ ^([1-9]|1[0-7])$ ]]
for task in document code reason; do
    test "$(wc -w <".lab/$task-2048.txt")" = 2048
done
unset LAB_OP_TRACE LAB_REPLAY LAB_ISOLATE_KV LAB_STATIC_SPLIT
if (( layers < 17 )); then export LAB_STATIC_SPLIT=1; fi
export LAB_SUITE=1 LAB_FULL_BATCH=1 LAB_TRACE_LAYERS="$layers"
mkdir -p .lab/accuracy
prefix=.lab/accuracy/$mode-$layers
rc=0
./trace-handoff.sh "$model" "$mode" >"$prefix.csv" 2>"$prefix.log" || rc=$?
if (( rc > 1 )) || ! grep -q "offloaded $layers/17 layers" "$prefix.log" || [[ $(wc -l <"$prefix.csv") != 52 ]]; then
    echo "Incomplete run, see $prefix.log" >&2
    exit 2
fi
awk -F, '$3=="device" {n++; pass+=($5<0.001 && $6==1); if ($5>=0.001 || !$6) print}
    END {print pass+0, "of", n, "device checks passed"}' "$prefix.csv"
exit "$rc"
