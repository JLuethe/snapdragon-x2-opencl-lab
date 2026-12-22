#!/bin/bash
set -euo pipefail
d=${1:?fresh directory}
b=$V1/build/bin
s=$V1/llama.cpp
m=${2:?validated IQ repack directory}
test "$(cat "$m/sustained/exit")" = 0
mkdir "$d"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 90 taskset -c 6-8 uclampset -m 0 -M 340 "${@:2}"; }
run compile c++ -O2 -Wall -Werror -std=c++17 -I"$s/include" -I"$s/ggml/include" sme-iq-tiny.cpp -L"$b" -Wl,-rpath,"$b" -lllama -lggml-cpu -lggml-base -lggml -o "$d/probe"
run fixture "$d/probe" "$d/synthetic.gguf" create
for label in a-stock a-sme;do
    if [[ $label == *-stock ]];then
        run "$label" env X2_GENERATE=1 "$d/probe" "$d/synthetic.gguf" stock
        test "$(grep -c 'repack tensor.*iq4_nl' "$d/$label/log")" = 2
    else
        run "$label" env X2_GENERATE=1 X2_IQ_REUSE=1 X2_SME_PANEL=1 X2_SME_TRACE=1 LD_LIBRARY_PATH="$m/module:$b" "$d/probe" "$d/synthetic.gguf" sme
        test "$(grep -c '^reuse_nl' "$d/$label/log")" = 4
        test "$(grep -c '^nl_decode' "$d/$label/log")" = 512
    fi
    cmp "$d/a-stock/out" "$d/$label/out"
done
