#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ ! -f .lab/3b.gguf ]]; then
    curl -fsSL --retry 2 https://huggingface.co/bartowski/Llama-3.2-3B-Instruct-GGUF/resolve/5ab33fa94d1d04e903623ae72c95d1696f09f9e8/Llama-3.2-3B-Instruct-Q4_0.gguf -o .lab/3b.gguf
fi
echo '4d491003bf6b470e4d04233824c5c939b76d6c81974ba17a3ff207343e1d8e85  .lab/3b.gguf' |sha256sum -c -
for round in 1 2 3; do
    modes=(x2 pr34503)
    if [[ $round == 2 ]]; then modes=(pr34503 x2); fi
    for mode in "${modes[@]}"; do
        ./measure.sh "$mode" .lab/3b.gguf ".lab/fa-$round-$mode" -p 0 -n 64 -fa 1 -d 4096 -r 3
    done
done
