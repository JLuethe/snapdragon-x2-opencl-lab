#!/usr/bin/env bash
# Fetch a clean master snapshot. Never run the submission watcher from this check.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
root=$PWD/.lab/upstream-ci
mkdir -p "$root"
exec 9>"$root/lock"
flock -n 9 || exit 0
[[ -d "$root/mirror.git" ]] || git init --bare -q "$root/mirror.git"
remote=https://github.com/ggml-org/llama.cpp.git
if [[ ${1:-} == --portable-check ]]; then
    sha=6a72ead8115d17ffe8d37bd32d49cd1135548f96
else
    sha=$(git ls-remote --exit-code "$remote" refs/heads/master | cut -f1)
fi
[[ $sha =~ ^[0-9a-f]{40}$ ]]
out=$root/$sha
if [[ ${1:-} == --portable-check ]]; then
    out=$root/portable-$sha
    test ! -e "$out"
fi
mkdir -p "$out"
if [[ ${1:-} == --changed-only && -s $out/report.txt ]]; then
    ln -sfn "$sha" "$root/latest"
    cat "$out/report.txt"
    exit 0
fi
if ! git -C "$root/mirror.git" cat-file -e "$sha^{commit}" 2>/dev/null; then
    git -C "$root/mirror.git" fetch -q --no-tags --depth 1 "$remote" "$sha"
fi
git -C "$root/mirror.git" update-ref refs/heads/snapshot "$sha"
work=$(mktemp -d "$root/work-XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir "$work/src" "$work/build"
git -C "$root/mirror.git" archive "$sha" |tar -xf - -C "$work/src"
if [[ ${1:-} == --portable-check ]]; then
    for patch in patches/{argsort,address-space,uniform,moe}.patch candidates/{discovery,driver-6a72,shuffle}.patch; do
        git apply --directory="${work#"$PWD"/}/src" "$patch"
    done
fi
cp upstream-devices.cpp address-test.c "$work/src/"
box=(bwrap --unshare-all --die-with-parent --new-session --clearenv --setenv PATH /usr/bin
    --setenv HOME /tmp --ro-bind /usr /usr --symlink usr/lib /lib --symlink usr/bin /bin
    --proc /proc --dev /dev --tmpfs /tmp --ro-bind "$PWD/.lab/root/usr" /mesa
    --ro-bind "$work/src" /src --bind "$work/build" /build --chdir /build)
run=("${box[@]}" --dev-bind /dev/dri/renderD128 /dev/dri/renderD128 --ro-bind /sys /sys --tmpfs /usr/share
     --ro-bind "$PWD/.lab/root/usr/share/clc" /usr/share/clc --setenv LD_LIBRARY_PATH /mesa/lib
     --setenv OCL_ICD_VENDORS /mesa/lib/libRusticlOpenCL.so --setenv RUSTICL_ENABLE freedreno
     --setenv GGML_OPENCL_KERNEL_CACHE_DIR /tmp/cache)
"${box[@]}" cmake -S /src -B /build -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF -DGGML_BACKEND_DL=ON \
    -DGGML_OPENCL=ON -DOpenCL_INCLUDE_DIR=/mesa/include -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_SERVER=OFF \
    -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF >"$out/configure.log" 2>&1
"${box[@]}" cmake --build /build --target ggml-opencl test-backend-ops -j4 >"$out/build.log" 2>&1
"${box[@]}" c++ -std=c++17 -I/src/ggml/include /src/upstream-devices.cpp -L/build/bin -Wl,-rpath,/build/bin -lggml -lggml-base -o bin/probe
"${box[@]}" cc -I/mesa/include /src/address-test.c -lOpenCL -o bin/compiler
"${run[@]}" bin/probe >"$out/devices.txt" 2>"$out/registration.log"
grep -q 'loaded OpenCL backend' "$out/registration.log"
echo "revision=$sha" >"$out/summary.tmp"
echo "build=pass" >>"$out/summary.tmp"
for k in argsort mul_mm_q4_k_f32_l4_lm;do
    flags=()
    [[ $k != argsort ]] || flags=(--argsort)
    src=/src/ggml/src/ggml-opencl/kernels/$k.cl
    if "${run[@]}" bin/compiler "$src" "$src" "${flags[@]}" >"$out/$k.log" 2>&1;then
        result=pass
    elif grep -q 'input.cl:.*error:' "$out/$k.log";then
        result=compile-error
    else
        cat "$out/$k.log" >&2; exit 1
    fi
    echo "$k=$result" >>"$out/summary.tmp"
done
if grep -q 'GPUOpenCL .*X2-90' "$out/devices.txt";then
    echo 'registration=pass' >>"$out/summary.tmp"
    status=0
    "${run[@]}" bin/test-backend-ops test -b GPUOpenCL -o ARGSORT,MUL_MAT,MUL_MAT_ID \
        -p 'k_dim=128,n_exp=64|type_a=q4_0,type_b=f32,(m=40,n=2,|n_mats=512,n_used=10,b=0,m=256,n=1,)' \
        --output csv >"$out/ops.csv" 2>"$out/ops.log" || status=$?
    python3 summarize.py "$out/ops.csv" >"$out/ops-summary.csv" || status=1
    if [[ $status == 0 ]] && awk -F, 'NR>1 && ($4>0 || $5>0) {bad=1} NR>1 && $3>0 {seen[$1]=1} END{exit bad || !(seen["ARGSORT"]&&seen["MUL_MAT"]&&seen["MUL_MAT_ID"])}' "$out/ops-summary.csv";then
        echo 'ops=pass' >>"$out/summary.tmp"
    else echo 'ops=failed-or-incomplete' >>"$out/summary.tmp";fi
else
    grep -q 'drop unsupported device' "$out/registration.log"
    printf 'registration=rejected\nops=skipped\n' >>"$out/summary.tmp"
fi
mv "$out/summary.tmp" "$out/report.txt"
if [[ ${1:-} != --portable-check ]]; then ln -sfn "$sha" "$root/latest"; fi
cat "$out/report.txt"
