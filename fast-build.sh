#!/usr/bin/env bash
# Keep the scalar reference module intact. Only substitute the workgroup reduction.
set -euo pipefail
cd "$(dirname "$0")"
tree=.lab/fast-src
mkdir -p "$tree"
cp -a .lab/lab-src/. "$tree/"
python3 - "$tree/ggml/src/ggml-opencl/kernels/mul_mat_id_utils.cl" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1])
s=p.read_text()
marker='    local float partial[64];'
assert s.count(marker)==1
p.write_text(s.replace(marker,'''    if (get_num_sub_groups() == 1) {
        float total = sub_group_reduce_add(sum);
        if (lane == 0) out[row] = total;
        return;
    }
'''+marker))
PY
cmake -S "$tree" -B .lab/fast-module -DCMAKE_BUILD_TYPE=Release -DGGML_OPENMP=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_SERVER=OFF -DGGML_BACKEND_DL=ON \
    -DGGML_OPENCL=ON -DOpenCL_INCLUDE_DIR="$PWD/.lab/root/usr/include" \
    -DGGML_OPENCL_USE_ADRENO_KERNELS=OFF -DGGML_OPENCL_USE_ADRENO_BIN_KERNELS=OFF
cmake --build .lab/fast-module -j4 --target ggml-opencl
