#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .lab/attention
LAB_OP_TRACE=1 LAB_REPLAY=1 LAB_TRACE_LAYERS=17 LAB_STATIC_SPLIT=1 \
    ./trace-handoff.sh "$1" "${3:-q4attn}" .lab/document-2048.txt >".lab/attention/$2.csv" 2>".lab/attention/$2.log"
awk -F, 'NR>1 && $6>0 {n[$3]++;if($7+0>m[$3])m[$3]=$7}END{for(k in n)print k,n[k],m[k]}' ".lab/attention/$2.csv"
