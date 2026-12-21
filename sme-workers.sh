#!/bin/bash
set -euo pipefail
d=${1:?fresh absolute directory}
mkdir "$d"
b=$V1/build/bin
run(){ bash "$H/scripts/isolated-run.sh" "$d/$1" 2 1 60 taskset -c "$2" uclampset -m 0 -M 340 "${@:3}"; }
run build 0 clang -march=armv9-a+sme -O3 -ffp-contract=on -Wall -Werror -pthread sme-workers.c -o "$d/work" -L"$b" -Wl,-rpath,"$b" -lggml-cpu -lggml-base -lm
for label in smoke mixed small large;do
    rounds=${ROUNDS:-1200}
    case "$label" in
        smoke) cores=(0 1 6 7); rounds=6;;
        mixed) cores=(0 1 6 7);;
        small) cores=(0 1 2 3);;
        large) cores=(6 7 8 9);;
    esac
    caps=()
    for cpu in "${cores[@]}";do caps+=("$(cat /sys/devices/system/cpu/cpu$cpu/cpu_capacity)");done
    run "$label" "$(IFS=,;echo "${cores[*]}")" env LD_LIBRARY_PATH="$b" "$d/work" "$rounds" "${cores[@]}" "${caps[@]}"
    test "$(wc -l < "$d/$label/out")" = "$((1+3*rounds))"
done
run report 0 python3 sme-worker-report.py "$d"
