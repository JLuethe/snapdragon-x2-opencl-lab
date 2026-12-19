#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmake -S .lab/stock -B .lab/host -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF
cmake --build .lab/host -j4 --target llama-server
