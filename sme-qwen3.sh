#!/bin/bash
# Additional architecture correctness gate on the existing fixed numeric histories.
set -euo pipefail
d=$(realpath "$1")
dest=${2:-$d/qwen3}
model=$H/local/models/Qwen3-8B-Q4_K_M.gguf
test -s "$model"
test -e "$d/performance/verified-pair"
test "$(cat "$d/edge-test/exit")" = 0
mkdir "$dest"
b=$V1/build/bin
for mode in stock pair; do
    config=(LD_LIBRARY_PATH="$b")
    if [[ $mode == pair ]]; then config=(LD_LIBRARY_PATH="$d/module:$b" X2_SME_REPACK=1 X2_SME_PAIR=1); fi
    bash "$H/scripts/isolated-run.sh" "$dest/$mode" 10 1 120 taskset -c 6-9 uclampset -m 0 -M 340 \
        env -i PATH=/usr/bin LC_ALL=C "${config[@]}" X2_SME_TRACE=1 X2_CAPTURE="$dest/$mode/logits" bash -ec '
        { printf g; for name in prose code; do
            f="$3/$name/input.ids"
            test "$(wc -w < "$f")" = 128
            printf "b128 "; tr -d "\n" < "$f"
        done; printf q; } | "$1/probe" "$2" "$4" cpu 7 f16
    ' _ "$d/performance" "$model" "$H/local/windows/q25" "$H/local/trace/control-0/input.ids"
    test "$(grep -c '^done$' "$dest/$mode/out")" = 3
done
test "$(grep -c '^stripe,' "$dest/pair/log")" -gt 0
test "$(stat -c %s "$dest/stock/logits")" = $((24*151936*4))
cmp "$dest"/{stock,pair}/out
cmp "$dest"/{stock,pair}/logits
