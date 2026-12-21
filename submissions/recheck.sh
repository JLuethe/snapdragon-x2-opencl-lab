#!/usr/bin/env bash
# Use inside the isolated runner with an empty destination and a full revision.
set -euo pipefail
dest=$(realpath "$1")
sha=$2
[[ $sha =~ ^[0-9a-f]{40}$ ]]
mkdir "$dest/snapshot"
export GIT_CEILING_DIRECTORIES="$dest"
patches=(submissions/{argsort,moe,workgroups}/change.patch candidates/portable-{mv,q8}.patch patches/address-space.patch)
for patch in "${patches[@]}";do
    file=$(awk '/^\+\+\+ /{print substr($2,3);exit}' "$patch")
    [[ $file =~ ^ggml/src/ggml-opencl/[a-zA-Z0-9_./-]+$ && $file != *..* ]]
    mkdir -p "$dest/snapshot/$(dirname "$file")"
    curl --max-time 15 -fsSL "https://raw.githubusercontent.com/ggml-org/llama.cpp/$sha/$file" -o "$dest/snapshot/$file"
    if git -C "$dest/snapshot" apply --check "$PWD/$patch"; then
        echo "applies $patch"
    elif git -C "$dest/snapshot" apply -R --check "$PWD/$patch"; then
        echo "already applied $patch"
    else
        echo "drift $patch"
        exit 1
    fi
done
k=ggml/src/ggml-opencl/kernels/argsort.cl
cp "$dest/snapshot/$k" "$dest/before.cl"
git -C "$dest/snapshot" apply "$PWD/submissions/argsort/change.patch"
mv "$dest/snapshot/$k" "$dest/after.cl"
cp "$dest/before.cl" "$dest/snapshot/$k"
cc -Wall -Wextra -I.lab/root/usr/include address-test.c -lOpenCL -o "$dest/compiler"
