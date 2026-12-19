#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${2:?htp or an OpenCL test module}
case $mode in htp) n=16384;; guard|tile128|q8match|half-a|half-b|tile48) n=2048;; *) exit 2;;esac
out=.lab/cache-test-$mode
rc=0
LAB_ISOLATE_KV=1 ./trace-handoff.sh "$1" "$mode" ".lab/document-$n.txt" >"$out.csv" 2>"$out.log" || rc=$?
[[ $rc -le 1 && $(wc -l <"$out.csv") == 18 ]]
grep -q '^KV_ROUNDTRIP,exact' "$out.log"
{ echo type,layer,changed,total,nmse; grep '^KV,' "$out.log"|cut -d, -f2-; } >"$out-layers.csv"
{ echo cpu_replacement,step,nmse,top_match; grep '^SWAP,' "$out.log"|cut -d, -f2-; } >"$out-swap.csv"
[[ $(wc -l <"$out-layers.csv") == 33 && $(wc -l <"$out-swap.csv") == 49 ]]
echo "$mode completed. Numerical gate exit $rc"
