#!/bin/bash
set -euo pipefail
d=${1:?fresh directory}
b=$V1/build/bin
flags=()
flags+=(-DX2_BANK_UNPACK)
mkdir "$d" "$d/module"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 90 taskset -c 6-9 uclampset -m 0 -M 340 "${@:2}"; }
run qbuild clang -march=armv9-a+sme -O3 -ffp-contract=off -Wall -Werror sme-direct-test.c -o "$d/unit" -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lm
run qtest "$d/unit"
run tile clang -O3 -Wall -Werror -march=armv9-a+sme -ffp-contract=off -DX2_DIRECT_INPUT -DX2_BANK_MODULE -DX2_BANK_PACKED -DX2_BANK_VECTOR "${flags[@]}" -fPIC -c sme-k-bank.c -o "$d/module/panel.o"
run link env PANEL_DIR="$d/module" V1="$V1" X2_BANK_MODULE=1 X2_BANK_WIDE=1 X2_DIRECT_INPUT=1 python3 sme-module.py
run compile c++ -O2 -Wall -Werror -std=c++17 -I"$V1/llama.cpp/ggml/include" sme-bank-graph.cpp -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lggml -o "$d/graph"
run timed env X2_BANK_WIDE=1 X2_PACKED_BASE=1 X2_SME_TRACE=1 LD_LIBRARY_PATH="$d/module:$b" "$d/graph"
test "$(grep -c '^x2_panel ' "$d/timed/log")" = 84
test "$(grep -c 'repack tensor' "$d/timed/log")" = 24
awk -F, 'NR>1 && $9!=0 {exit 1} END{if(NR!=73)exit 1}' "$d/timed/out"
run report python3 sme-bank-wide-report.py "$d"
if [[ ${2:-} == repeat ]]; then
    mkdir "$d/repeat"
    run repeat/timed env X2_BANK_REPEAT=1 X2_BANK_WIDE=1 X2_PACKED_BASE=1 LD_LIBRARY_PATH="$d/module:$b" "$d/graph"
    run repeat/report python3 sme-bank-wide-report.py "$d/repeat"
fi
