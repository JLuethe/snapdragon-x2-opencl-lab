#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .lab/root .lab/cache
pacman -Sp --print-format '%h %l' clinfo opencl-mesa opencl-headers > .lab/packages
while read -r hash url; do
    file=".lab/${url##*/}"
    curl -fsSL --retry 2 "$url" -o "$file"
    echo "$hash  $file" | sha256sum -c -
    bsdtar -xf "$file" -C .lab/root usr
done < .lab/packages
cc -O2 -Wall -Wextra -I.lab/root/usr/include probe.c -lOpenCL -o .lab/probe
if [[ ${1:-} == --runtime-only ]]; then exit 0; fi
rev=ca6e2e460e78f6f2ae2771ceb532136a3b4f1db2
if [[ ! -d .lab/llama/.git ]]; then
    git init .lab/llama
    git -C .lab/llama fetch --depth 1 https://github.com/ggml-org/llama.cpp "$rev"
    git -C .lab/llama checkout --detach FETCH_HEAD
fi
test "$(git -C .lab/llama rev-parse HEAD)" = "$rev"
