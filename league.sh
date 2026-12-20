#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
model=$(realpath "${1:?Llama 3.2 1B Q4_0 GGUF required}")
out=.lab/league
mkdir -p "$out"
sha256sum "$model" |cut -d' ' -f1 >"$out/model.sha256"
grep -qx fa0390e7c043f89ae1847bd6682d748041a99d4ef3de0e0b27d33b6af97a8be8 "$out/model.sha256"
if (( $# == 1 )); then set -- "$model" tile128 cpu vulkan htp; fi
for mode in "${@:2}"; do
    case "$mode" in
        cpu) extra=(env LD_PRELOAD="$PWD/.lab/ops-cpu/bin/libggml-cpu.so.1");;
        htp) extra=(env GGML_HEXAGON_MM_SELECT=2 GGML_HEXAGON_FA_SELECT=0);;
        vulkan|tile128) extra=();;
        *) exit 2;;
    esac
    "${extra[@]}" ./measure.sh "$mode" "$model" "$out/$mode" -p 2048,4096 -n 32 -b 2048 -ub 2048 -r 3 -fa 1
done
