#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
model=$(realpath "${1:?provide the Llama 3.2 1B Q4_0 model}")
mkdir -p .lab/scaling
ulimit -c 0
systemd-run --user --scope -q -p MemoryMax=14G -p MemorySwapMax=0 timeout 300 \
    taskset -c 6-17 env LD_PRELOAD="$PWD/.lab/ops-cpu/bin/libggml-cpu.so.1" \
    GGML_OPENCL_OPFILTER='RMS_NORM|ROPE|FLASH_ATTN_EXT|SWIGLU|SILU|GLU' \
    ./stock-run q4cpu llama-bench -v -m "$model" -o json -t 12 -dev GPUOpenCL \
    -ngl 4 -nopo 1 -nkvo 1 -b 2048 -ub 2048 -fa 1 -p 2048 -n 0 -r 3 \
    >.lab/scaling/speed.json 2>.lab/scaling/speed.log
grep -q 'offloaded 4/17' .lab/scaling/speed.log
python3 - <<'PY'
import json
from pathlib import Path
(row,) = json.loads(Path(".lab/scaling/speed.json").read_text())
if not (row["devices"] == "GPUOpenCL" and row["no_op_offload"] and row["no_kv_offload"]
        and row["n_gpu_layers"] == 4 and len(row["samples_ts"]) == 3):
    raise ValueError("wrong placement or incomplete run")
keys = "devices n_gpu_layers no_op_offload no_kv_offload n_prompt n_batch n_ubatch n_threads flash_attn avg_ts samples_ts build_commit test_time".split()
print(json.dumps({k: row[k] for k in keys}, indent=2))
PY
