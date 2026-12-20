#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .lab/layout
c++ -O2 -std=c++17 -Wall -Wextra -I.lab/root/usr/include dot-probe.cpp -lOpenCL -o .lab/layout/dot
for form in packed vector mixed; do
    ./rusticl env MESA_SHADER_CACHE_DISABLE=true IR3_SHADER_DEBUG=disasm .lab/layout/dot "$form" \
        >".lab/layout/$form.csv" 2>".lab/layout/$form.log"
done
