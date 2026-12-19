#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(mktemp -d .lab/preflight-XXXXXX)
env -u LAB_SIMULATE_WIDTH_MISMATCH ./stock-run lab llama-bench --list-devices >"$out/accept" 2>&1
grep 'GPUOpenCL: Adreno' "$out/accept"
LAB_SIMULATE_WIDTH_MISMATCH=1 ./stock-run lab llama-bench --list-devices >"$out/reject" 2>&1
grep 'incompatible Rusticl subgroup configuration' "$out/reject"
if grep -q 'GPUOpenCL: Adreno' "$out/reject"; then exit 1; fi
