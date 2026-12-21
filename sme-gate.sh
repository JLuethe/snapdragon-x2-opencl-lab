#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
d=${PANEL_DIR:-.lab/panel}
b="$V1/build/bin"
run(){ python3 "$H/scripts/guard.py" --seconds 60 --growth-gib 1 --stop-c 68 -- taskset -c 0-3 "$@"; }
sed 's/auto m=llama_model_default_params();/& m.use_extra_bufts=false;/;s/n_threads_batch=12/n_threads_batch=4/' "$H/scripts/greedy.cpp" >"$d/greedy.cpp"
run c++ -I"$H/scripts" -O3 -std=c++17 -I"$V1/llama.cpp/include" -I"$V1/llama.cpp/ggml/include" "$d/greedy.cpp" -L"$b" -Wl,-rpath,"$b" -lllama -lggml-base -lggml -o "$d/greedy"
for mode in stock sme;do
    opts=()
    if [[ $mode == sme ]];then opts=(X2_SME_PANEL=1);fi
    run env -u X2_SME_PANEL LD_LIBRARY_PATH="$PWD/$d:$b" "${opts[@]}" "$d/greedy" "$M" "$H/local/64.ids" cpu 7 q8 <<<gq >"$d/$mode.ids" 2>"$d/$mode.log" || { tail "$d/$mode.log";exit 1; }
    tail -2 "$d/$mode.log"
done
grep '^x2_panel ' "$d/sme.log"
grep -qx done "$d/stock.ids"
cmp "$d/stock.ids" "$d/sme.ids"
