#!/bin/bash
# Graph-only alternate shapes. Use the pre-existing b12973 build tree.
set -euo pipefail
d=${1:?fresh absolute directory}
bash sme-stripe-check.sh "$d"
b=$V1/build/bin
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 3 1 90 taskset -c 0-3 uclampset -m 0 -M 380 "${@:2}"; }
sed -e 's/std::pair{256,1536}.*}){/std::pair{384,1024},{768,3072},{1024,4608},{512,4864}}){/' \
    -e 's/{1,32,64,128}/{1,16,32,64,96,128}/' "$d/graph.cpp" > "$d/held.cpp"
run compile-held c++ -std=c++17 -O2 -I"$V1/llama.cpp/ggml/include" "$d/held.cpp" -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lggml -o "$d/held"
run held-check env LD_LIBRARY_PATH="$d/module:$b" X2_SME_TRACE=1 X2_SME_PAIR=1 "$d/held"
test "$(grep -c '^stripe,' "$d/held-check/log")" = 80
test "$(grep -c '^pair,' "$d/held-check/log")" = 45
test "$(wc -l < "$d/held-check/out")" = 97
run report python3 sme-policy-report.py "$d"
