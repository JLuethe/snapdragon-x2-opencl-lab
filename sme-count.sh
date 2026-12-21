#!/usr/bin/env bash
set -euo pipefail
d=.lab/group
b="$V1/build/bin"
for label in "$@";do
    opts=()
    repack=0
    case "$label" in
      *-default) repack=1;;
      *-paired) opts=(X2_SME_PANEL=1 X2_PANEL_PAIR=1);;
      *-grouped) opts=(X2_SME_PANEL=1 X2_GROUPED=1);;
      *) exit 2;;
    esac
    test ! -e "$d/$label.err"
    bash probe-guard.sh env -u X2_SME_PANEL -u X2_STREAM -u X2_GROUPED -u X2_PANEL_PAIR \
      LD_LIBRARY_PATH="$PWD/$d:$b" "${opts[@]}" uclampset -m 0 -M 380 taskset -c 6-9 \
      "$H/local/bus-counter" "$b/llama-bench" -m "$M" -ngl 0 -t 4 --repack "$repack" \
      -p 128 -n 0 -b 128 -ub 128 -r 3 -o json >"$d/$label.json" 2>"$d/$label.err" || { tail "$d/$label.err";exit 1; }
    if [[ $repack == 0 ]];then grep '^x2_panel ' "$d/$label.err";fi
    grep 'samples_ts' "$d/$label.json"
    tail -2 "$d/$label.err"
    sleep 6
done
