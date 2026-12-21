#!/usr/bin/env bash
set -euo pipefail
d=.lab/vk-suite
for item in "$@";do
    scope=all
    mask=65535
    case "$item" in
       default) mask=0;;
       full32) mask=0;;
       attn|ffn) scope=$item;;
       prefix-*) n=${item#prefix-}; ((n>=1 && n<=16)); mask=$(((1<<n)-1));;
       omit-*) n=${item#omit-}; ((n>=0 && n<16)); mask=$((65535^(1<<n)));;
       *) exit 2;;
    esac
    if [[ -f $d/$item.ok ]];then continue;fi
    test ! -e "$d/$item.err" || exit 1
    bash vk-suite.sh "$item" "$d/seed.txt" "$scope" "$mask" 0 1
    sleep 4
done
