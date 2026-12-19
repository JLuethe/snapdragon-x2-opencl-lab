#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export LAB_LONG=1 LAB_DIAGNOSTIC=1 GGML_HEXAGON_MM_SELECT=2 GGML_HEXAGON_FA_SELECT=0
exec ./htp-logits.sh "$1"
