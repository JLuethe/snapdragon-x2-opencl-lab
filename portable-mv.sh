#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
python3 portable-mv.py
c++ -O2 -std=c++17 -Wall -Wextra -I.lab/root/usr/include portable-mv.cpp -lOpenCL -o .lab/portable-mv
./rusticl .lab/portable-mv
