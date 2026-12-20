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
case "${2:-q4}" in
    q4) op=MUL_MAT; pattern='type_a=q4_0,type_b=f32,m=16,n=1,k=256,' ;;
    argsort) op=ARGSORT; pattern='k_dim=128,n_exp=64,n_tok=1,top_k=8$' ;;
    experts) op=MUL_MAT_ID; pattern='type_a=q4_0,type_b=f32,n_mats=4,n_used=2,b=0,m=64,n=16,k=96,' ;;
    1|3|32) op=FLASH_ATTN_EXT; pattern="hsk=64,hsv=64,nh=4,nr23=\\[1,1\\],kv=113,nb=$2,mask=1,sinks=1,.*type_K=f16,type_V=f16," ;;
    *) exit 2 ;;
esac
exec ./rusticl env GGML_BACKEND_PATH="$module" GGML_OPENCL_KERNEL_CACHE_DIR="/tmp/merged-$1" \
  "$PWD/.lab/host/bin/test-backend-ops" test -b GPUOpenCL -o "$op" -p "$pattern" --output csv
