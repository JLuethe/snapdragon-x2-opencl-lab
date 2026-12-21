#!/usr/bin/env bash
# Fixed-size CPU and OpenCL handoff comparison. Run inside the lab guard.
set -eu
ulimit -c 0
cd "$(dirname "$0")"
model=$(realpath "${1:?Llama 1B GGUF}")
ids=$(realpath "${2:?64 Llama token IDs}")
test "$(stat -c %s "$model")" = 773025920
test "$(wc -w <"$ids")" = 64
lib="$PWD/.lab/host/bin"
module="$PWD/.lab/opencl-a1b437e1217a3452d2dcfd073f135da3ca791fa6/portable-build/bin/libggml-opencl.so"
if [[ ${LAB_MASK_CACHE:-0} == 1 ]];then module="$PWD/.lab/mask-cache/libggml-opencl.so";fi
test -f "$module"
tmp=$(mktemp -d .lab/sync-XXXXXX)
echo "temporary directory $tmp" >&2
c++ -std=c++17 -O2 -fPIC -shared -I.lab/root/usr/include cl-count.cpp -o "$tmp/profile.so" -Wl,--no-as-needed -l:libOpenCL.so.1 -ldl
ldd -r "$tmp/profile.so" >"$tmp/links" 2>&1
grep -q "libOpenCL.so.1 => /" "$tmp/links"
if grep -q "undefined symbol" "$tmp/links"; then exit 1; fi
c++ -std=c++17 -O2 -I.lab/stock/include -I.lab/stock/ggml/include handoff.cpp \
    -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o "$tmp/control"
./rusticl env -u LAB_EVENTS -u LAB_TRACE_HANDOFF -u LAB_OP_TRACE -u LAB_LONG -u GGML_OPENCL_OPFILTER \
    LD_PRELOAD="$PWD/$tmp/profile.so" LAB_SYNC_PROFILE=1 GGML_BACKEND_PATH="$module" GGML_OPENCL_KERNEL_CACHE_DIR=/tmp/merged-portable \
    LAB_SHORT_CONTROL=1 "$tmp/control" "$model" GPUOpenCL "$ids"
