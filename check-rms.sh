#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
c++ -std=c++17 -O2 -Wall -Wextra -ffp-contract=off -I.lab/root/usr/include check-rms.cpp -lOpenCL -o .lab/check-rms
./rusticl .lab/check-rms
