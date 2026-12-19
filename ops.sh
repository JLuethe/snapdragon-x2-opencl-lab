#!/usr/bin/env bash
# Compare supported OpenCL cases to the upstream CPU reference.
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")"
mode=${1:-guard}
out=$(mktemp -d .lab/ops-XXXXXX)
echo "$out"
rc=0
systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 timeout 600 \
    ./stock-run "$mode" test-backend-ops test -b GPUOpenCL \
    -o "${OPS:-MUL_MAT,MUL_MAT_ID,FLASH_ATTN_EXT}" \
    -p '(type_a|type_K)=(f16|f32|q4_0|q5_0|q4_K|q5_K|q6_K|iq4_xs),' --output csv \
    >"$out/tests.csv" 2>"$out/runtime.log" || rc=$?
python3 summarize.py "$out/tests.csv" | tee "$out/summary.csv"
exit "$rc"
