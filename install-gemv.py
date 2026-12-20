"""Wire single-token Q4_0 and Llama 1B Q6_K into the private Rusticl build."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
vector = "--vector" in sys.argv
host = root / "ops/mul_mat.cpp"
text = host.read_text()
a = text.index("static bool ggml_cl_mm_q4_0_f32(")
b = text.index("static bool ggml_cl_mm_q4_1_f32(", a)
code = text[a:b].replace("if (ne11 < 32)", "if (ne11 != 1 && ne11 < 32)")
code = code.replace("CEIL_DIV(ne01, 64)*nth0", "CEIL_DIV(ne01, (ne11 == 1 ? nth0 : 64))*nth0")
assert "ne11 == 1 ?" in code
text = text[:a] + code + text[b:]
marker = "    // GEMM using local memory\n"
assert text.count(marker) == 1
text = text.replace(marker, """    if (ne11 == 1 && src0t == GGML_TYPE_Q4_0 && src1t == GGML_TYPE_F32 &&
        ggml_cl_mm_q4_0_f32(backend, src0, src1, dst)) return;

""" + marker)
a = text.index("    kernel = backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32_flat;")
b = text.index("    CL_CHECK(clSetKernelArg(kernel,", a)
text = text[:b] + """    if (ne00 == 2048 && ne01 == 128256 && ne11 == 1 && ne12 == 1 && ne13 == 1 &&
        nth0 == 64 && nth1 == 2) ndst = 64;

""" + text[b:]
if vector:
    assert text.count("nth0 == 64 && nth1 == 2) ndst = 64;") == 1
    text = text.replace("nth0 == 64 && nth1 == 2) ndst = 64;", "nth0 == 64 && nth1 == 2) ndst = 8;")
host.write_text(text)
q4 = root / "kernels/mul_mm_q4_0_f32_l4_lm.cl"
src = q4.read_text()
pos = src.index("    local char4 a[")
q4.write_text(src[:pos] + Path("gemv-q4.cl").read_text() + src[pos:])
q6 = root / "kernels/mul_mv_q6_k_f32_flat.cl"
src = q6.read_text()
pos = src.index("    src1 =", src.index("kernel void kernel_mul_mv_q6_K_f32_flat"))
q6.write_text("""inline float lab_div(float a, float b) {
    float v = a/b;
    return fma(fma(-v, b, a), 1.0f/b, v);
}
""" + src[:pos] + """    local float lab_d[8], lab_inv[8];
    local char4 lab_q[512];
""" + ("    local float lab_peak[128];\n    local int lab_sum[128];\n" if vector else "")
              + Path("gemv-q6-vec.cl" if vector else "gemv-q6.cl").read_text() + src[pos:])
