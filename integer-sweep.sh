#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
c++ -std=c++17 -O3 -Wall -Wextra -I.lab/root/usr/include integer-sweep.cpp -lOpenCL -o .lab/integer-sweep
systemd-run --user --scope -q -p MemoryMax=4G -p MemorySwapMax=0 timeout 240 ./rusticl .lab/integer-sweep "$@"
