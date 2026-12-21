#!/usr/bin/env bash
# Verify separate prompt and decode hooks against the unmodified CPU runtime.
set -euo pipefail
d=${1:?decode graph workspace}
fixtures=${2:?Llama fixture root}
b="$V1/build/bin"
test "$(cat "$d/summary/exit")" = 0
test "$(cat "$fixtures/convert/exit")" = 0
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 5 1 90 taskset -c 6-9 uclampset -m 0 -M 340 "${@:2}"; }
sed 's/n_threads_batch=12/n_threads_batch=4/' "$H/scripts/greedy.cpp" >"$d/probe.cpp"
run probe-build c++ -I"$H/scripts" -O3 -std=c++17 -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" "$d/probe.cpp" -L"$b" -Wl,-rpath,"$b" -lllama -lggml-base -lggml -o "$d/probe"
for name in q25 llama; do
    windows="$H/local/windows/$name"
    if [[ $name == q25 ]]; then
        model="$H/local/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
        control="$H/local/trace/control-0/input.ids"
        vocab=151936
    else
        model="$fixtures/fixture.gguf"
        control="$windows/control/input.ids"
        vocab=128256
    fi
    for mode in stock both; do
        opts=(LD_LIBRARY_PATH="$b")
        if [[ $mode == both ]]; then
            opts=(LD_LIBRARY_PATH="$d/module:$b" X2_NEON_DECODE=1 X2_SME_REPACK=1)
        fi
        label=$name-$mode
        run "$label" env -i PATH=/usr/bin LC_ALL=C "${opts[@]}" X2_CAPTURE="$d/$label/logits" \
            X2_DECODE_TRACE=1 X2_SME_TRACE=1 bash -e -o pipefail -c '
            { printf g; for name in prose code; do
                f="$3/$name/input.ids"
                test "$(wc -w < "$f")" = 128
                printf "b128 "; tr -d "\n" < "$f"
              done; printf q; } | "$1/probe" "$2" "$4" cpu 7 f16
        ' _ "$d" "$model" "$windows" "$control"
        test "$(grep -c '^done$' "$d/$label/out")" = 3
        test "$(stat -c %s "$d/$label/logits")" = "$((24*vocab*4))"
    done
    grep -q '^stripe,' "$d/$name-both/log"
    grep -q '^decode,' "$d/$name-both/log"
    cmp "$d/$name-"{stock,both}/out
    cmp "$d/$name-"{stock,both}/logits
    echo "$name passed"
done
