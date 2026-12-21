#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
python3 fuse-pack.py
c++ -O2 -Wall -Wextra -std=c++17 -I.lab/root/usr/include fuse-pack.cpp -lOpenCL -o .lab/fuse-pack
./rusticl .lab/fuse-pack
