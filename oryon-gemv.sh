#!/usr/bin/env bash
set -euo pipefail
d=${1:?fresh output directory}
mkdir "$d"
b="$V1/build/bin"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 3 1 100 taskset -c 6-9 uclampset -m 0 -M 340 "${@:2}"; }
run build env V1="$V1" python3 sme-stripe-build.py "$d/module" --decode
sed -e 's/assert(getenv("X2_SME_PANEL"));/unsetenv("X2_NEON_DECODE");/' \
    -e 's/x.data(),false)/x.data(),true)/' \
    -e 's/{1,32,64,128}/{1}/' -e 's/i<4;i++/i<16;i++/' \
    -e 's/if(i%2){v=b.run(be);u=a.run(be);}else{u=a.run(be);v=b.run(be);}/auto alt=[\&](){setenv("X2_NEON_DECODE","1",1);double t=b.run(be);unsetenv("X2_NEON_DECODE");return t;}; if(i%2){v=alt();u=a.run(be);}else{u=a.run(be);v=alt();}/' \
    -e 's/if(i>=0)printf/assert(changed==0);if(i>=0)printf/' \
    -e 's/plain_panel_us/decode_us/' sme-shapes.cpp > "$d/graph.cpp"
run compile c++ -std=c++17 -O2 -Wall -I"$V1/llama.cpp/ggml/include" "$d/graph.cpp" -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lggml -o "$d/graph"
run check env LD_LIBRARY_PATH="$d/module:$b" X2_DECODE_TRACE=1 "$d/graph"
grep -q '^decode,' "$d/check/log"
run timing env LD_LIBRARY_PATH="$d/module:$b" "$d/graph"
