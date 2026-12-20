#!/usr/bin/env bash
# Original or extended histories, exact CPU round trips and strict device NMSE + greedy token checks.
set -euo pipefail
cd "$(dirname "$0")"
model=$(realpath "${1:?provide the Llama 3.2 1B Q4_0 model}")
mode=${2:-tile128}
layers=${3:-17}
[[ $mode == tile128 || $mode == q4cpu || $mode == q4fast || $mode == q4gate || $mode == q4norm || $mode == q4pack || $mode == q8sum || $mode == q8both || $mode == q8match ]]
[[ $layers =~ ^([1-9]|1[0-7])$ ]]
cases=3
suffix=
if [[ -n ${LAB_EXTENDED:-} ]]; then
    cases=9
    suffix=-extra
    for n in 2048 4096 8192; do
        for task in api bench graph; do test "$(wc -w <".lab/$task-$n.txt")" = "$n"; done
    done
else
    for task in document code reason; do test "$(wc -w <".lab/$task-2048.txt")" = 2048; done
fi
unset LAB_OP_TRACE LAB_REPLAY LAB_ISOLATE_KV LAB_STATIC_SPLIT
if [[ -z ${LAB_EXTENDED:-} ]]; then unset LAB_EXTENDED; fi
if [[ -n ${LAB_CPU_NORM_ATTN:-} ]]; then suffix+=-mm; fi
if [[ -n ${LAB_COUNT:-} ]]; then suffix+=-count-${LAB_ROUTE:-control}; fi
if [[ -n ${LAB_ALL_CORES:-} ]]; then suffix+=-all; fi
if (( layers < 17 )); then export LAB_STATIC_SPLIT=1; fi
export LAB_SUITE=1 LAB_FULL_BATCH=1 LAB_TRACE_LAYERS="$layers"
mkdir -p .lab/accuracy
prefix=.lab/accuracy/$mode-$layers$suffix
rc=0
./trace-handoff.sh "$model" "$mode" >"$prefix.csv" 2>"$prefix.log" || rc=$?
if (( rc > 1 )) || ! grep -q "offloaded $layers/17 layers" "$prefix.log" || [[ $(wc -l <"$prefix.csv") != $((17*cases+1)) ]]; then
    echo "Incomplete run, see $prefix.log" >&2
    exit 2
fi
awk -F, '$3=="device" {n++; pass+=($5<0.001 && $6==1); if ($5>=0.001 || !$6) print}
    END {print pass+0, "of", n, "device checks passed"}' "$prefix.csv"
exit "$rc"
