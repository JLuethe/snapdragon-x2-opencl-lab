#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
for backend in tile128 q8match htp; do
    LAB_OP_TRACE=1 ./trace-handoff.sh "$1" "$backend" .lab/document-2048.txt \
        >".lab/ops-$backend.csv" 2>".lab/ops-$backend.log"
    test "$(wc -l <".lab/ops-$backend.csv")" -gt 100
done
