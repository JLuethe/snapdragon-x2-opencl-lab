#!/bin/bash
set -euo pipefail
d=${1:?fresh directory}
b=$V1/build/bin
s=$V1/llama.cpp
m=${2:?validated native directory}
test "$(cat "$m/sustained/exit")" = 0
test "$(grep -c '^native_nl ' "$m/sustained/log")" = 966
mkdir "$d"
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 90 taskset -c 6-8 uclampset -m 0 -M 340 "${@:2}"; }
run compile c++ -O2 -Wall -Werror -std=c++17 -I"$s/include" -I"$s/ggml/include" sme-iq-tiny.cpp -L"$b" -Wl,-rpath,"$b" -lllama -lggml-cpu -lggml-base -lggml -o "$d/probe"
run fixture "$d/probe" "$d/synthetic.gguf" create
for test in prompt decode;do
    mkdir "$d/$test"
    flags=()
    expected=48
    if [[ $test == decode ]];then flags+=(X2_GENERATE=1);expected=4;fi
    for label in a-stock a-sme b-sme b-stock;do
        if [[ $label == *-stock ]];then
            run "$test/$label" env "${flags[@]}" "$d/probe" "$d/synthetic.gguf" stock
        else
            run "$test/$label" env "${flags[@]}" X2_NL_NATIVE=1 X2_SME_PANEL=1 X2_SME_TRACE=1 LD_LIBRARY_PATH="$m/module:$b" "$d/probe" "$d/synthetic.gguf" sme
            test "$(grep -c '^native_nl ' "$d/$test/$label/log")" = "$expected"
        fi
        test "$(grep -c 'repack tensor.*iq4_nl' "$d/$test/$label/log")" = 2
        cmp "$d/$test/a-stock/out" "$d/$test/$label/out"
    done
done
