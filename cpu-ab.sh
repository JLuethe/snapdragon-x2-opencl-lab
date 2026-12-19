#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "$1" in
 build)
 for v in neon clang sve; do
    cc=cc cxx=c++ arch=armv8.6-a+fp16+i8mm
    if [[ $v == sve ]]; then arch+=+sve; fi
    if [[ $v == clang ]]; then cc=clang cxx=clang++; fi
    CC=$cc CXX=$cxx cmake -G "Unix Makefiles" -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -S .lab/stock -B .lab/$v-cpu -DCMAKE_BUILD_TYPE=Release -DGGML_NATIVE=OFF \
       -DGGML_CPU_ARM_ARCH="$arch" -DGGML_OPENMP=OFF -DGGML_BACKEND_DL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
    cmake --build .lab/$v-cpu -j5 --target ggml-cpu
 done;;
 stock|pkg|neon|clang|sve|ops|scalar|pr33924|pr21958)
    model=$(realpath "$2")
    v=$1; shift 2
    cmd=(./stock-run cpu llama-bench)
    if [[ $v == pkg ]]; then cmd=(./hexagon-run)
    elif [[ $v != stock ]]; then
        lib="$PWD/.lab/$v-cpu/bin/libggml-cpu.so.1"
        test -f "$lib"
        cmd=(env LD_PRELOAD="$lib" .lab/host/bin/llama-bench)
    fi
    exec systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 timeout 240 taskset -c 6-17 "${cmd[@]}" -m "$model" -t 12 -dev none -ngl 0 -nopo 1 -fa 1 -p 512,2048 -n 0 -r 2 --no-warmup -o json "$@";;
 *) exit 2;;
esac
