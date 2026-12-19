#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
out=$(mktemp -d .lab/prefill-check-XXXXXX)
echo "$out"
args=(llama-completion --no-repack -v -ngl 0 -m "${1:?provide a model}" -t 12 -c 512 -n 24
      -fa on --no-conversation --no-display-prompt --temp 0 --seed 1 --no-warmup
      -p "$(printf 'Hello %.0s' {1..150})The capital of France is")
for mode in cpu prefill; do
    dev=none
    if [[ $mode == prefill ]]; then dev=GPUOpenCL; fi
    timeout 120 env GGML_SCHED_DEBUG=2 taskset -c 6-17 ./stock-run "$mode" "${args[@]}" -dev "$dev" \
        >"$out/$mode.txt" 2>"$out/$mode.log"
done
grep -m1 -E 'node .*MUL_MAT\):.*\[OpenC' "$out/prefill.log"
test -s "$out/cpu.txt"
diff -u "$out/cpu.txt" "$out/prefill.txt"
