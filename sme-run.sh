#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
d=${PANEL_DIR:-.lab/panel}
mkdir -p "$d"
b="$V1/build/bin"
run(){ python3 "$H/scripts/guard.py" --seconds 110 --growth-gib 1 --stop-c 68 -- "$@"; }
if [[ $1 == build ]];then
    flags=(-march=armv9-a+sme -O3 -fPIC -Wall -Wextra)
    run taskset -c 0 clang "${flags[@]}" sme-test.c -o "$d/check" -pthread -L"$b" -Wl,-rpath,"$b" -lggml-base -lm
    run taskset -c 0-3 "$d/check" >"$d/check.csv"
    run taskset -c 0 clang "${flags[@]}" -c sme-panel.c -o "$d/panel.o"
    run taskset -c 0 python3 sme-module.py
    LD_LIBRARY_PATH="$PWD/$d:$b" ldd "$b/llama-bench" |grep 'libggml-cpu'
    exit
fi
for label in "$@";do
    opts=(); repack=0; if [[ $label == *-repack ]];then repack=1;fi
    if [[ $label == *-sme ]]; then opts=(X2_SME_PANEL=1); fi
    test ! -e "$d/$label.err"
    run env -u X2_SME_PANEL LD_LIBRARY_PATH="$PWD/$d:$b" "${opts[@]}" uclampset -m 0 -M 380 taskset -c 0-3 "$b/llama-bench" \
        -m "$M" -ngl 0 -t 4 --repack "$repack" -p 128 -n 0 -b 128 -ub 128 -r 3 -o json >"$d/$label.json" 2>"$d/$label.err" || { tail "$d/$label.err"; exit 1; }
    if [[ $label == *-sme ]]; then grep '^x2_panel ' "$d/$label.err"; fi
    tail -1 "$d/$label.err"
    sleep 5
done
