#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
test ! -e .lab/dot-events.err
bash probe-guard.sh taskset -c 0 c++ -O2 -Wall -Wextra -std=c++17 -I.lab/root/usr/include dot-events.cpp -lOpenCL -o .lab/dot-events
bash probe-guard.sh taskset -c 0-1 ./rusticl .lab/dot-events >.lab/dot-events.csv 2>.lab/dot-events.err || { tail -6 .lab/dot-events.err;exit 1; }
test "$(wc -l <.lab/dot-events.csv)" = 29
cp .lab/dot-events.csv results/dot-events.csv
tail -1 .lab/dot-events.err
