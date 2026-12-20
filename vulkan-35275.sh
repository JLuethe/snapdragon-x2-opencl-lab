#!/usr/bin/env bash
# Build only. Use the first patch's parent for a matched comparison.
set -euo pipefail
cd "$(dirname "$0")"
base=a5377922fc65d365f423e58a6999dbbfddbda2bd
tip=d5e0eb68afd59d5b1270378611f51b24e396de95
repo=.lab/vk35275.git
test -d "$repo" || git init --bare -q "$repo"
if ! git -C "$repo" cat-file -e "$base^{commit}" 2>/dev/null; then
    git -C "$repo" fetch --depth=4 --no-tags https://github.com/ggml-org/llama.cpp.git "$tip"
fi
test "$(git -C "$repo" rev-parse "$tip~3")" = "$base"
git -C "$repo" diff --stat "$base" "$tip"
for rev in "$base" "$tip"; do
    out=$PWD/.lab/vk35275/$rev
    if [[ ! -f "$out/src/CMakeLists.txt" ]]; then
        mkdir -p "$out/src"
        git -C "$repo" archive "$rev" |tar -xC "$out/src"
    fi
    cmake -S "$out/src" -B "$out/build" -DCMAKE_BUILD_TYPE=Release -DGGML_BACKEND_DL=ON \
        -DVulkan_INCLUDE_DIR="$PWD/.lab/vk/usr/include" -DGGML_VULKAN=ON -DLLAMA_BUILD_TESTS=OFF \
        -DLLAMA_BUILD_SERVER=OFF -DGGML_OPENMP=OFF
    cmake --build "$out/build" --target ggml-vulkan -j2
    sha256sum "$out/build/bin/libggml-vulkan.so"
done
