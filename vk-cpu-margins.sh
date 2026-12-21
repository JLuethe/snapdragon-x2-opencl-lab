#!/usr/bin/env bash
set -euo pipefail
lib=$PWD/.lab/host/bin
case "$1" in
build)
    sed '/^static double nmse(/,$d' handoff.cpp > "$2/control.cpp"
    cat vk-cpu-margins.cpp >> "$2/control.cpp"
    c++ -std=c++17 -O2 -I. -I.lab/stock/include -I.lab/stock/ggml/include "$2/control.cpp" \
       -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o "$2/control";;
run)
    exec env -i LAB_SHORT_CONTROL=1 LC_ALL=C "$2/control" "$3" "$4" "$5" "$6";;
*) exit 2;;
esac
