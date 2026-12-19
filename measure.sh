#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
mode=$1 model=$2 out=$3; shift 3
case $mode in
    cpu) args=(./stock-run cpu llama-bench -dev none -ngl 0 -nopo 1);;
    vulkan) args=(./stock-run vulkan llama-bench -dev Vulkan0 -ngl 99);;
    vk0) args=(./stock-run vulkan llama-bench -dev Vulkan0 -ngl 0);;
    prefill) args=(./stock-run prefill llama-bench -dev GPUOpenCL -ngl 0);;
    htp) args=(./hexagon-run -dev HTP0 -ngl 99);;
    x2|pr34503|profile|guard|tile128|q8match|half-a|half-b|lab|tile32|tile16|tile48|q6-rows) args=(./stock-run "$mode" llama-bench -dev GPUOpenCL -ngl 99);;
    *) exit 2;;
esac
awk '/MemAvailable/ {exit ($2 < 30*1024*1024)}' /proc/meminfo
systemd-run --user --scope -q -p MemoryMax=29G -p MemorySwapMax=0 timeout 300 \
    taskset -c 6-17 "${args[@]}" -m "$model" -t 12 -o json -v "$@" > "$out.json" 2>"$out.log"
python - "$out.json" "$mode" <<'PY'
import json,sys
rows=json.load(open(sys.argv[1]))
assert rows
for row in rows:
    assert row['avg_ts']>0
    if sys.argv[2] in ('prefill', 'vk0'):
        assert row['gpu_info'] and row['n_gpu_layers']==0
    elif sys.argv[2]!='cpu':
        assert row['gpu_info'] and row['n_gpu_layers']>0
    print(sys.argv[2],row['n_prompt'],row['n_gen'],round(row['avg_ts'],2))
PY
if [[ $mode == prefill || $mode == vk0 ]]; then
    device=OpenCL
    if [[ $mode == vk0 ]]; then device=Vulkan0; fi
    grep -E "$device compute buffer size = +[1-9]" "$out.log" | tail -4
elif [[ $mode != cpu ]]; then
    grep -E 'offloaded [1-9][0-9]*/' "$out.log" | tail -1
fi
