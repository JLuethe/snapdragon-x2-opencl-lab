#!/usr/bin/env bash
set -euo pipefail
d=$(realpath "${1:?existing stripe workspace}")
b=$V1/build/bin
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 3 1 60 taskset -c 0-2 uclampset -m 0 -M 380 "${@:2}"; }
# Three workers, tail shapes, block count boundaries, zero and constant rows.
sed -e 's/threads(be,4)/threads(be,3)/' \
    -e 's/std::pair{256,1536}.*}){/std::pair{32,256},{96,768},{40,512},{128,9216},{128,9472}}){/' \
    -e 's/k\*128/k*160/' -e 's/{1,32,64,128}/{1,2,31,32,33,64,96,160}/' \
    -e '/for(float \&f:x)f=value();/a\        std::fill_n(x.data(),k,0.0f);std::fill_n(x.data()+k,k,-0.25f);' \
    -e '/for(float \&f:row)f=value();/a\            if(j==0 || j==1)std::fill(row.begin(),row.end(),j ? -0.5f : 0.0f);' \
    -e 's/assert(power>0 \&\& err\/power<1e-9)/assert(err==0)/' \
    -e 's/err\/power,changed/power?err\/power:0,changed/' "$d/graph.cpp" > "$d/edge.cpp"
run edge-compile c++ -std=c++17 -O2 -I"$V1/llama.cpp/ggml/include" "$d/edge.cpp" -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lggml -o "$d/edge"
run edge-test env ${X2_SME_PAIR:+X2_SME_PAIR=1} LD_LIBRARY_PATH="$d/module:$b" X2_SME_TRACE=1 "$d/edge"
test "$(grep -c '^stripe,' "$d/edge-test/log")" = 60
test "$(wc -l < "$d/edge-test/out")" = 161
