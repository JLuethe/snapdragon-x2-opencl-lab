#!/usr/bin/env bash
set -euo pipefail
lib="$PWD/.lab/host/bin"
run(){ bash "$H/scripts/isolated-run.sh" "$N/$1" 3 1 45 taskset -c 0-1 "${@:2}"; }
run transfer-compile c++ -std=c++17 -O2 -Wall -I.lab/stock/ggml/include vk-projection.cpp -L"$lib" -Wl,-rpath,"$lib" -lggml -lggml-base -lggml-cpu -o "$N/matrix"
for order in forward reverse;do
    flags=()
    modes=(vk cl)
    if [[ $order == reverse ]];then flags=(LAB_REVERSE=1);modes=(cl vk);fi
    for mode in "${modes[@]}"; do
        prefix=()
        module="$PWD/.lab/vk35275/d5e0eb68afd59d5b1270378611f51b24e396de95/build/bin/libggml-vulkan.so"
        if [[ $mode == cl ]];then
            prefix=(./rusticl env LAB_CL=1 GGML_OPENCL_KERNEL_CACHE_DIR=/tmp/cache-q4pack)
            module="$PWD/.lab/fanout-module/bin/libggml-opencl.so"
        fi
        run "transfer-$order-$mode" env -u LAB_REVERSE -u LAB_CL -u LAB_ACC32 -u GGML_VK_DISABLE_F16 \
            "${prefix[@]}" env LAB_TIMED=1 LAB_TRANSFERS=1 "${flags[@]}" GGML_BACKEND_PATH="$module" \
            "$N/matrix" "$V/models/v2a.gguf" Cascade-V2a blk.0.ssm_out.weight
    done
done
