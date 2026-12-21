#!/usr/bin/env bash
set -euo pipefail
d=.lab/vk-suite
mkdir -p "$d"
lib="$PWD/.lab/host/bin"
module="$PWD/.lab/vk35275/d5e0eb68afd59d5b1270378611f51b24e396de95/build/bin/libggml-vulkan.so"
if [[ $1 == build ]];then
    { echo '#include <sstream>';echo 'struct ggml_tensor; static bool precision(ggml_tensor *,bool,void *);'
      sed '/^int main(/,$d; /ctx = llama_init_from_model/i\        if(dev)c.cb_eval=precision;
      ' handoff.cpp
      cat vk-suite.cpp
    } >"$d/suite.cpp"
    echo "IDS $(cat "$H/local/64.ids")" >"$d/seed.txt"
    bash probe-guard.sh taskset -c 0 c++ -std=c++17 -O2 -I. -I.lab/stock/include -I.lab/stock/ggml/include "$d/suite.cpp" -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o "$d/suite"
    exit
fi
test ! -e "$d/$1.err"
opts=()
if [[ $1 == full32* ]];then opts=(GGML_VK_DISABLE_F16=1);fi
bash probe-guard.sh env -u GGML_VK_DISABLE_F16 "${opts[@]}" GGML_BACKEND_PATH="$module" LAB_SHORT_CONTROL=1 \
    uclampset -m 0 -M 420 taskset -c 0-3 "$d/suite" "$M" "$2" "$3" "$4" "$5" "$6" >"$d/$1.csv" 2>"$d/$1.err" || { tail -4 "$d/$1.err";exit 1; }
test "$(wc -l <"$d/$1.csv")" -eq $(($6+1))
tail -1 "$d/$1.err";tail -1 "$d/$1.csv"
touch "$d/$1.ok"
