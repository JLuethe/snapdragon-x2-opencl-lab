#!/usr/bin/env bash
# Check each patch independently against an immutable upstream revision.
set -euo pipefail
cd "$(dirname "$0")"
rev=${1:?provide full SHA}
[[ $rev =~ ^[0-9a-f]{40}$ ]]
base=$PWD/.lab/source-check/$rev
mkdir -p "$base"
echo "revision=$rev"
for patch in patches/{address-space,argsort,moe,uniform}.patch rusticl.patch candidates/{discovery,shuffle,driver}.patch; do
    while read -r path; do
        mkdir -p "$base/$(dirname "$path")"
        if ! test -s "$base/$path"; then
            curl -fsSL --max-time 8 "https://raw.githubusercontent.com/ggml-org/llama.cpp/$rev/$path" -o "$base/$path.tmp"
            mv "$base/$path.tmp" "$base/$path"
        fi
    done < <(sed -n 's|^--- ./\(ggml/.*\)$|\1|p' "$patch")
    if (cd "$base" && git apply --no-index --check "$OLDPWD/$patch"); then
        echo "$patch applies"
    elif (cd "$base" && git apply --no-index -R --check "$OLDPWD/$patch"); then
        echo "$patch reverse-applies"
    else
        echo "$patch inspect"
    fi
done
