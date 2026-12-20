"""Match the tuned Arm two-row Q4_1 loop, which rounds the scaled dot before adding."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
path = root / "kernels/mul_mm_q4_1_f32_l4_lm.cl"
src = path.read_text()
expr = "acc[c][r] = fma((float)dots[c][r], da[mr+r]*db[nc+c], acc[c][r]);"
if src.count(expr) != 1:
    raise ValueError("unexpected Q4_1 accumulator")
path.write_text("#pragma OPENCL FP_CONTRACT OFF\n" + src.replace(expr,
    "acc[c][r] += (float)dots[c][r] * (da[mr+r]*db[nc+c]);"))
host = root / "ops/mul_mat.cpp"
text = host.read_text()
start = text.index('#include "mul_mm_q4_1_f32_l4_lm.cl.h"')
end = text.index('CL_CHECK(clReleaseProgram(prog))', start)
code = text[start:end]
if code.count("kernel_src.c_str(), compile_opts") != 1:
    raise ValueError("unexpected Q4_1 compiler flags")
host.write_text(text[:start] + code.replace("kernel_src.c_str(), compile_opts",
                 'kernel_src.c_str(), "-cl-std=CL3.0"') + text[end:])
