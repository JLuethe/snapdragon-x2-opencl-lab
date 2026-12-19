#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LAB_DIAGNOSTIC=1
for mode in default 22 23 32 11 00 20 21; do
  unset GGML_HEXAGON_MM_SELECT GGML_HEXAGON_FA_SELECT
  if [[ $mode != default ]]; then
    export GGML_HEXAGON_MM_SELECT=${mode:0:1} GGML_HEXAGON_FA_SELECT=${mode:1:1}
  fi
  out=.lab/precision-$mode
  rc=0
  ./htp-logits.sh "$1" >"$out.csv" 2>"$out.log" || rc=$?
  [[ $rc -le 1 && $(wc -l <"$out.csv") == 5 ]]
  echo "$mode gate=$rc"
done
