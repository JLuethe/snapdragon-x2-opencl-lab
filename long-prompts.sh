#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
model=${1:-$HOME/local-ai/qwen4-cpu/accel-research/downloads/small.gguf}
for round in 1 2 3; do
    case $round in
        1) modes=(cpu x2 vk0 vulkan);;
        2) modes=(vulkan vk0 x2 cpu);;
        3) modes=(vk0 cpu vulkan x2);;
    esac
    for mode in "${modes[@]}"; do
        ./measure.sh "$mode" "$model" ".lab/long-$round-$mode" -p 512,2048 -n 0 -fa 1 -r 2
    done
done
