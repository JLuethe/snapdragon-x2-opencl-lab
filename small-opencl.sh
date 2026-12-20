#!/usr/bin/env bash
# One bounded dispatch family. Review the log before increasing the workload.
set -eu
cd "$(dirname "$0")"
ulimit -c 0
root="$PWD/.lab/opencl-a1b437e1217a3452d2dcfd073f135da3ca791fa6"
case "${1:-}" in
    stock|portable) module="$root/$1-build/bin/libggml-opencl.so" ;;
    *) exit 2 ;;
esac
test -e "$module"
exec ./rusticl env GGML_BACKEND_PATH="$module" GGML_OPENCL_KERNEL_CACHE_DIR="/tmp/merged-$1" \
  "$PWD/.lab/host/bin/test-backend-ops" test -b GPUOpenCL -o MUL_MAT \
  -p 'type_a=q4_0,type_b=f32,m=16,n=1,k=256,' --output csv
