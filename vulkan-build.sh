#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
read -r hash url < <(pacman -Sp --print-format '%h %l' vulkan-headers)
curl -fsSL "$url" -o .lab/vulkan-headers.pkg
echo "$hash  .lab/vulkan-headers.pkg" | sha256sum -c -
mkdir -p .lab/vk
bsdtar -xf .lab/vulkan-headers.pkg -C .lab/vk usr/include
cmake -S .lab/stock -B .lab/vulkan-module -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON \
  -DVulkan_INCLUDE_DIR="$PWD/.lab/vk/usr/include" -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF
cmake --build .lab/vulkan-module --target ggml-vulkan -j6
