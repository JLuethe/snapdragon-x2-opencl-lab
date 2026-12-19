#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
model=$(realpath "${1:?provide a 1B model}")
root=${ACCEL_ROOT:-$HOME/local-ai/qwen4-cpu/accel-research}
pkg="$root/linux-arm64-snapdragon/llama-b12973"
c++ -std=c++17 -O2 -I"$pkg/include" handoff.cpp -L"$pkg/lib" -Wl,-rpath,"$pkg/lib" -lllama -lggml -lggml-base -o .lab/htp-logits
python3 - "$model" >.lab/ids.txt <<'PY'
import contextlib,sys,tempfile
from pathlib import Path
from study import prompts,Worker
with tempfile.TemporaryDirectory(dir=".lab/cache") as tmp,contextlib.ExitStack() as stack:
    w=Worker('htp-cpu',Path(sys.argv[1]),Path(tmp).resolve(),stack)
    for size,task in [(64,'document'),(512,'code'),(1024,'reason'),(2048,'document')]:
        ids=prompts(w,size,task)
        assert len(ids)==size
        print(*ids)
PY
export LD_LIBRARY_PATH="$pkg/lib:$root/fastrpc-src/src/.libs"
export ADSP_LIBRARY_PATH="$pkg/lib"
export LAB_BACKEND_DIR="$pkg/lib"
systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 timeout 200 taskset -c 6-17 .lab/htp-logits "$model" "${2:-HTP0}" .lab/ids.txt
