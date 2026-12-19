#!/usr/bin/env bash
# Run in the lab against a local llama.cpp clone. Only a temporary index changes.
set -euo pipefail
cd "$(dirname "$0")"
repo=${1:-../.lab/upstream-check}
base=$(cat base.txt)
scratch=$(mktemp -d)
trap 'rm -f "$scratch/index" "$scratch/index.lock"; rmdir "$scratch"' EXIT
export GIT_INDEX_FILE="$scratch/index"
for name in argsort moe workgroups; do
    git -C "$repo" read-tree "$base"
    git -C "$repo" apply --cached --whitespace=error "$PWD/$name/change.patch"
    git -C "$repo" diff --cached --check "$base"
    git -C "$repo" diff --cached --stat "$base"
done
