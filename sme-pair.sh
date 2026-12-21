#!/bin/bash
# Compare paired streaming with the existing stripe, using the stock path as oracle.
set -euo pipefail
d=${1:?fresh absolute directory}
[[ $d = /* ]]
bash sme-stripe-check.sh "$d"
b=$V1/build/bin
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 3 1 90 taskset -c 0-3 uclampset -m 0 -M 380 "${@:2}"; }
run oracle env LD_LIBRARY_PATH="$d/module:$b" X2_SME_TRACE=1 X2_SME_PAIR=1 "$d/graph"
test "$(grep -c '^stripe,' "$d/oracle/log")" = 75
X2_SME_PAIR=1 bash sme-stripe-edge.sh "$d"
sed -e '/auto alt=/!s/unsetenv("X2_SME_REPACK");/setenv("X2_SME_REPACK","1",1);unsetenv("X2_SME_PAIR");/' \
    -e '/auto alt=/s/X2_SME_REPACK/X2_SME_PAIR/g' \
    -e 's/packed_us,stripe_us/stripe_us,pair_us/' \
    -e 's/{1,32,64,128}/{64,96,128}/' -e 's/i<4;i++/i<8;i++/' "$d/graph.cpp" > "$d/pair.cpp"
run pair-build c++ -std=c++17 -O2 -I"$V1/llama.cpp/ggml/include" "$d/pair.cpp" -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lggml -o "$d/pair"
run pair-run env LD_LIBRARY_PATH="$d/module:$b" X2_SME_TRACE=1 "$d/pair"
test "$(grep -c '^stripe,' "$d/pair-run/log")" = 270
test "$(wc -l < "$d/pair-run/out")" = 121
