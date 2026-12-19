#!/usr/bin/env bash
# Reproduce the isolated runs serially. Each numerical result is retained even on a tolerance miss.
set -euo pipefail
cd "$(dirname "$0")"
model=${1:?1B GGUF required}
ulimit -c 0
python3 trace-prompts.py "$model" --extra
for mode in q8match half-a half-b tile128; do ./variant-build.sh "$mode"; done
for mode in htp guard tile48 q8match; do ./isolate-cache.sh "$model" "$mode"; done
cc -O3 -march=native -fopenmp -Wall -Wextra -I.lab/root/usr/include bandwidth.c -lOpenCL -o .lab/bandwidth
OMP_NUM_THREADS=12 ./rusticl taskset -c 6-17 .lab/bandwidth >.lab/bandwidth.csv
for mode in tile48 half-b half-a guard q8match; do
    ./measure.sh "$mode" "$model" ".lab/speed-$mode" -p 2048 -n 0 -fa 1 -r 3
done
./tune.sh large >.lab/large-screen.csv
for task in document code reason; do ./split-check.sh "$model" tile48 5 "$task"; done
./split-check.sh "$model" htp 5
LAB_STATIC_SPLIT=1 ./split-check.sh "$model" htp 2
for task in reason code document; do LAB_STATIC_SPLIT=1 ./split-check.sh "$model" tile48 2 "$task"; done
./split-bench.sh "$model"
./tile-check.sh "$model"
python3 thermal.py tile48 "$model"
