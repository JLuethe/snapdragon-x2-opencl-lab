#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${2:?tile48 or htp}
layers=${3:?number of layers}
case "$mode" in tile48) n=2048;; htp) n=16384;; *) exit 2;; esac
[[ $layers =~ ^([1-9]|1[0-7])$ ]]
prefix=.lab/split-$mode-$layers
task=${4:-document}
case "$task" in
    document) ;;
    code|reason) [[ $mode == tile48 ]]; prefix=$prefix-$task ;;
    *) exit 2 ;;
esac
if [[ -n ${LAB_STATIC_SPLIT:-} ]]; then prefix=$prefix-static; fi
rc=0
LAB_TRACE_LAYERS="$layers" ./trace-handoff.sh "$1" "$mode" ".lab/$task-$n.txt" >"$prefix.csv" 2>"$prefix.log" || rc=$?
[[ $rc -le 1 && $(wc -l <"$prefix.csv") == 18 ]]
grep -F "offloaded $layers/17 layers" "$prefix.log"
echo "$mode $layers numerical exit $rc"
