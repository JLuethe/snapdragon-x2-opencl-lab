#!/usr/bin/env bash
# Synthetic transfer and prefix reuse checks. Separate controls for the two llama.cpp packages.
set -euo pipefail
cd "$(dirname "$0")"
model=${1:?model path}
a="$(printf 'Hello %.0s' {1..2048})The capital of France is"
b="$(printf 'World %.0s' {1..2048})The capital of France is"
for backend in "${@:2}"; do
    for threshold in 2048 10000; do
        ./hybrid.sh "$model" --backend "$backend" --threshold "$threshold" --tokens 32 \
            "The capital of France is" "$a" "$b" "$b Paris. The capital of Italy is" \
            >".lab/turns-$backend-$threshold.jsonl"
    done
done
