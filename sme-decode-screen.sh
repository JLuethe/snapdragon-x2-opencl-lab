#!/bin/bash
# Compare useful rows of padded SME against native width CPU repacking.
set -euo pipefail
d=${1:?verified policy workspace}
test "$(cat "$d/held-check/exit")" = 0
b="$V1/build/bin"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 3 1 90 taskset -c 0-3 uclampset -m 0 -M 340 "${@:2}"; }
test ! -e "$d/wide-probe.cpp"
sed -e 's/{1,32,64,128}/{1,2,4,8,16,32}/' \
    -e 's/b(be,m,k,n,w.data(),x.data(),true)/b(be,m,k,32,w.data(),x.data(),true)/' \
    -e 's/assert(changed==0);/if(n==32)assert(changed==0);/' \
    -e 's/stripe_us/padded_us/' -e 's/i<4;i++/i<8;i++/' "$d/graph.cpp" > "$d/wide-probe.cpp"
grep -q 'b(be,m,k,32,' "$d/wide-probe.cpp"
run wide-build c++ -std=c++17 -O2 -I"$V1/llama.cpp/ggml/include" "$d/wide-probe.cpp" -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lggml -o "$d/wide-probe"
run wide-check env LD_LIBRARY_PATH="$d/module:$b" X2_SME_TRACE=1 "$d/wide-probe"
test "$(grep -c '^stripe,' "$d/wide-check/log")" = 270
test "$(wc -l < "$d/wide-check/out")" = 241
