#!/usr/bin/env bash
set -euo pipefail
b="$V1/build/bin"
q="$H/local/models/qwen2.5-1.5b-instruct-q4_k_m.gguf"
run_case(){
 local mode=$1 model=$2 label=$3 repack=1 lib="$b"
 local args=()
 case "$mode" in
 profile) lib="$N/prof:$b";;
 sme) repack=0; lib="$PWD/.lab/kpanel:$b"; args=(X2_SME_PANEL=1);;
 stock) ;;
 *) exit 2;;
 esac
 bash "$H/scripts/isolated-run.sh" "$N/$label" 6 1 100 taskset -c 0-3 uclampset -m 0 -M 380 \
   env -u X2_SME_PANEL LD_LIBRARY_PATH="$lib" "${args[@]}" "$b/llama-bench" -m "$model" -ngl 0 -t 4 --repack "$repack" -p 128 -n 8 -b 128 -ub 128 -r 1 -o json
 if [[ $mode == profile ]]; then grep -q '^prof,worker0' "$N/$label/log"; fi
 if [[ $mode == sme ]]; then grep -q '^x2_panel 12 ' "$N/$label/log"; fi
}
if [[ $1 == profile ]]; then
 run_case profile "$q" profile-q
 run_case profile "$M" profile-l
elif [[ $1 == compare ]]; then
 cmp .lab/kpanel/{stock,sme}.ids
 grep -q '^x2_panel 12 ' .lab/kpanel/sme.log
 for i in 0 1 2 3; do
    modes=(stock sme)
    if (( i%2 )); then modes=(sme stock); fi
    for mode in "${modes[@]}"; do run_case "$mode" "$q" "pp-$mode-$i"; done
 done
else exit 2; fi
