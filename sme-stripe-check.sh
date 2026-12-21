#!/usr/bin/env bash
set -euo pipefail
b=$V1/build/bin
d=${1:?fresh workspace}
mkdir "$d"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 3 1 90 taskset -c 0-3 uclampset -m 0 -M 380 "${@:2}"; }
run build env V1="$V1" python3 sme-stripe-build.py "$d/module"
sed -e 's/assert(getenv("X2_SME_PANEL"));/unsetenv("X2_SME_REPACK");/' \
    -e 's/x.data(),false)/x.data(),true)/' \
    -e 's/if(i%2){v=b.run(be);u=a.run(be);}else{u=a.run(be);v=b.run(be);}/auto alt=[\&](){setenv("X2_SME_REPACK","1",1);double t=b.run(be);unsetenv("X2_SME_REPACK");return t;}; if(i%2){v=alt();u=a.run(be);}else{u=a.run(be);v=alt();}/' \
    -e 's/if(i>=0)printf/assert(changed==0);if(i>=0)printf/' \
    -e 's/plain_panel_us/stripe_us/' sme-shapes.cpp > "$d/graph.cpp"
run compile c++ -std=c++17 -O2 -Wall -I"$V1/llama.cpp/ggml/include" "$d/graph.cpp" -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lggml -o "$d/graph"
run check env LD_LIBRARY_PATH="$d/module:$b" X2_SME_TRACE=1 "$d/graph"
test "$(grep -c '^stripe,' "$d/check/log")" = 75
