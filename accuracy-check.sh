#!/usr/bin/env bash
# Original or extended histories, exact CPU round trips and strict device NMSE + greedy token checks.
set -euo pipefail
cd "$(dirname "$0")"
model=$(realpath "${1:?provide the Llama 3.2 1B Q4_0 model}")
mode=${2:-tile128}
layers=${3:-17}
case "$mode" in
    tile128|q4cpu|q4fast|q4gate|q4norm|q4pack|q4reuse|q4gemv|q4tile|q4vec|q4exact|q4idle|q4layout|q4mixed|q4attn|q4share|q4stream|q8sum|q8both|q8match) ;;
    *) exit 2 ;;
esac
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
# Keep the new full-depth GEMM experiments aligned with llama-bench -nopo 1.
if (( layers < 17 )) || [[ $mode == q4tile || $mode == q4vec || $mode == q4exact || $mode == q4idle || $mode == q4layout || $mode == q4mixed || $mode == q4attn || $mode == q4share || $mode == q4stream ]]; then export LAB_STATIC_SPLIT=1; fi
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
