#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
d=.lab/portable-q8
test ! -e "$d/test.err"
python3 portable-q8.py
git -C .lab/stock apply --check "$PWD/candidates/portable-q8.patch"
bash probe-guard.sh taskset -c 0 c++ -O2 -std=c++17 -Wall -Wextra -I.lab/root/usr/include "$d/test.cpp" -lOpenCL -o "$d/check"
bash probe-guard.sh taskset -c 0-1 ./rusticl "$d/check" >"$d/test.csv" 2>"$d/test.err" || { tail -8 "$d/test.err";exit 1; }
tail -1 "$d/test.err"
test "$(wc -l <"$d/test.csv")" -eq 13
cp "$d/test.csv" results/portable-q8.csv
