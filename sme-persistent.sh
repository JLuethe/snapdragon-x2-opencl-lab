#!/usr/bin/env bash
set -euo pipefail
b="$V1/build/bin"
d=.lab/persistent-sweep
mkdir "$d"
sed -e 's/K=256/K=2304/' -e 's/iter<40/iter<5/;s/elapsed\/40/elapsed\/5/;s/t<=4/t<=2/' \
    -e '/^struct arm/i#include "sme-persistent.h"' \
    -e 's/) x2_panel(/) if(getenv("X2_BANK")) persistent(arg->fmt,arg->ith,arg->nth); else x2_panel(/' \
    -e '/int fmt=formats/a\        if(fmt==F_K)continue;' \
    -e '/for(int j=0;j<N;j++)for(int i=0;i<M;i++)/i\        if(getenv("X2_BANK")){ double s=now(); prepare_bank(fmt); fprintf(stderr,"%d,%.3f,%zu\\n",fmt,now()-s,sizeof(bank)+sizeof(scales)); }' \
    sme-test.c >"$d/check.c"
run(){ bash probe-guard.sh taskset -c 0-1 uclampset -m 0 -M 320 "$@"; }
run clang -I. -march=armv9-a+sme -O3 -Wall -Wextra "$d/check.c" -o "$d/check" -pthread -L"$b" -Wl,-rpath,"$b" -lggml-base -lm
run env -u X2_BANK -u X2_REUSE X2_GROUPED=1 "$d/check" >"$d/grouped.csv"
run env X2_BANK=1 "$d/check" >"$d/bank.csv" 2>"$d/bank.err" || { tail "$d/bank.err";exit 1; }
cat "$d/bank.err"
for g in 1 4 16 32 72;do
    run env X2_BANK=1 X2_GROUP_SIZE="$g" "$d/check" >"$d/bank-$g.csv"
done
run clang -march=armv9-a+sme -O3 -Wall -Wextra sme-transition.c -o "$d/modes"
objdump -d "$d/modes" >"$d/modes.asm"
for op in smstart smstop zero;do grep -w "$op" "$d/modes.asm"|head -2;done
run taskset -c 0 "$d/modes" >"$d/modes.csv"
