#!/usr/bin/env bash
# CPU only. Invoke from the OpenCL lab with H and V1 exported.
set -euo pipefail
d=$(realpath "${1:?private stripe workspace}")
module=$d/module
b=$V1/build/bin
q="$H/local/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
windows="$H/local/windows/q25"
control="$H/local/trace/control-0/input.ids"
if [[ -n ${4:-} ]]; then
    d=$(realpath "$4")
    q="$d/fixture.gguf"
    test "$(cat "$d/convert/exit")" = 0
    windows="$H/local/windows/llama"
    control="$windows/control/input.ids"
fi
cores=0-3
cap=380
cache=q8
if [[ ${3:-} == performance ]];then
    cores=6-9
    cap=340
    cache=f16
    d=$d/performance
    mkdir -p "$d"
fi
test "$(cat "$module/../check/exit")" = 0
test "$(grep -c '^stripe,' "$module/../check/log")" = 75
run(){
    local mode=$1 label=$2
    shift 2
    local envs=(LD_LIBRARY_PATH="$b")
    if [[ $mode == stripe ]]; then envs=(LD_LIBRARY_PATH="$module:$b" X2_SME_REPACK=1); fi
    if [[ $mode == stripe && -n ${X2_SME_PAIR:-} ]]; then envs+=(X2_SME_PAIR=1); fi
    bash "$H/scripts/isolated-run.sh" "$d/$label" 6 1 90 taskset -c "$cores" uclampset -m 0 -M "$cap" env -i PATH=/usr/bin LC_ALL=C "${envs[@]}" "$@"
}
case "$2" in
gate)
    test ! -e "$d/probe.cpp"
    test "$(wc -w < "$control")" = 64
    for name in prose code; do test "$(wc -w < "$windows/$name/input.ids")" = 128; done
    sed 's/n_threads_batch=12/n_threads_batch=4/' "$H/scripts/greedy.cpp" >"$d/probe.cpp"
    run stock probe-build c++ -I"$H/scripts" -O3 -std=c++17 -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" "$d/probe.cpp" -L"$b" -Wl,-rpath,"$b" -lllama -lggml-base -lggml -o "$d/probe"
    for mode in stock stripe; do
        run "$mode" "gate-$mode" env X2_SME_TRACE=1 X2_CAPTURE="$d/gate-$mode/logits" bash -ec '
            { printf g; for name in prose code; do
                f="$3/$name/input.ids"
                printf "b128 "; tr -d "\n" < "$f"
              done; printf q; } | "$1/probe" "$2" "$5" cpu 7 "$4"
        ' _ "$d" "$q" "$windows" "$cache" "$control"
        test "$(grep -c '^done$' "$d/gate-$mode/out")" = 3
    done
    grep -q '^stripe,' "$d/gate-stripe/log"
    cmp "$d"/gate-{stock,stripe}/out
    cmp "$d"/gate-{stock,stripe}/logits
    if [[ -n ${X2_SME_PAIR:-} ]]; then touch "$d/verified-pair"; fi
    touch "$d/verified";;
bench)
    test -e "$d/verified"
    if [[ -n ${X2_SME_PAIR:-} ]]; then test -e "$d/verified-pair"; else test ! -e "$d/verified-pair"; fi
    for i in 0 1 2 3; do
        modes=(stock stripe)
        if ((i%2)); then modes=(stripe stock); fi
        for mode in "${modes[@]}"; do
            run "$mode" "q-$mode-$i" "$b/llama-bench" -m "$q" -ngl 0 -t 4 --repack 1 -p 128 -n 8 -b 128 -ub 128 -r 1 -o json
        done
    done;;
*) exit 2;;
esac
