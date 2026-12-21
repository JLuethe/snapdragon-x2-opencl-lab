#!/usr/bin/env bash
set -euo pipefail
lib="$PWD/.lab/host/bin"
module="$PWD/.lab/vk35275/d5e0eb68afd59d5b1270378611f51b24e396de95/build/bin/libggml-vulkan.so"
d="$N/restore-src"
mkdir "$d"
{ echo '#include <sstream>';echo 'struct ggml_tensor; static bool precision(ggml_tensor *,bool,void *);'
  sed '/^int main(/,$d; /ctx = llama_init_from_model/i\        if(dev)c.cb_eval=precision;
  ' handoff.cpp
  cat vk-suite.cpp
} >"$d/suite.cpp"
sed -n '61,64p' "$H/validation100.txt" >"$d/inputs"
bash "$H/scripts/isolated-run.sh" "$N/restore-build" 2 1 45 taskset -c 0 c++ -std=c++17 -O2 -I. -I.lab/stock/include -I.lab/stock/ggml/include "$d/suite.cpp" -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o "$d/suite"
bash "$H/scripts/isolated-run.sh" "$N/restore-mask" 5 1 45 taskset -c 0-3 uclampset -m 0 -M 420 \
    env -u GGML_VK_DISABLE_F16 GGML_BACKEND_PATH="$module" LAB_SHORT_CONTROL=1 LAB_VERIFY_RESTORE=1 \
    "$d/suite" "$M" "$d/inputs" all 8232 0 4
