#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
ulimit -c 0
model=${1:-$HOME/local-ai/qwen4-cpu/accel-research/downloads/small.gguf}
args=(-m "$model" -p 64 -n 16 -r 2 -t 12 -fa 0 -o json)
bench=.lab/build/bin/llama-bench
taskset -c 6-17 "$bench" "${args[@]}" -dev none -ngl 0 -nopo 1 > .lab/cpu.json
./rusticl "$bench" --list-devices 2>&1 | grep 'GPUOpenCL: Adreno'
timeout 120 ./rusticl taskset -c 6-17 "$bench" "${args[@]}" -dev GPUOpenCL -ngl 99 -v > .lab/gpu.json 2>.lab/gpu.log
grep -E 'offloaded [1-9][0-9]*/' .lab/gpu.log
python - <<'PY'
import json
for device in ("cpu", "gpu"):
    with open(f".lab/{device}.json") as f:
        rows = json.load(f)
    assert len(rows) == 2 and all(r["avg_ts"] > 0 for r in rows)
    for r in rows:
        print(device, "pp" if r["n_prompt"] else "tg", round(r["avg_ts"], 2), "tokens/s")
PY
