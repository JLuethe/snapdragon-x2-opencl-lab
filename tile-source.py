"""Parameterize the lab's packed Q4_0 template for the sweep and final build."""
from pathlib import Path
import sys

path = Path(sys.argv[1])
src = path.read_text()
start = src.index("#define TM")
end = src.index("// Both formats")
src = src[:start] + """
#ifndef BM
#define BM 64
#define BN 64
#define TM 4
#define TN 4
#define STRIP 0
#define VEC 0
#endif
#define PACKED 1
#define WG ((BM*BN)/(TM*TN))
#if (BM % TM) || (BN % TN) || (WG % BM) || (WG % BN) || WG < 64 || WG > 1024
#error Invalid tile
#endif
""" + src[end:]
src = src.replace("64*get_group_id(0), col = 64*", "BM*get_group_id(0), col = BN*")
src = src.replace("const int mr = (tid%(64/TM))*TM, nc = (tid/(64/TM))*TN;", """
    const int mr = (tid%(BM/TM))*(STRIP ? 1 : TM);
    const int nc = (tid/(BM/TM))*(STRIP ? 1 : TN);""")
src = src.replace("mr+r", "mr+r*(STRIP ? BM/TM : 1)").replace("nc+c", "nc+c*(STRIP ? BN/TN : 1)")
src = src.replace("a[8][64], b[8][64]", "a[8][BM], b[8][BN]").replace("da[64], db[64]", "da[BM], db[BN]")
a = src.index("        const int m = tid%64;")
b = src.index("        size_t base = (((size_t)batch",a)
c = src.index("        barrier",b)
weight = src[a:b].replace("64", "BM")
j = weight.index("        for (int j=tid/BM")
# VEC=3 distributes each block over four lanes. VEC=4 also pads local storage.
weight = weight[:j] + """#if VEC == 3 || VEC == 4
        for (int j=tid/BM; j<4; j+=WG/BM) {
            uint v = row+m < ne01 ? as_uint(vload4(block*4+j, weights)) : 0;
            a[j][m] = as_char4(((v & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
            a[j+4][m] = as_char4((((v >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u);
        }
#elif VEC == 2
        // Bias four unsigned nibbles at once. Each byte stays in [120,135],
        // so no carry can cross a byte boundary. Toggle the sign bit last.
        if (tid < BM) {
            uint4 v = row+m < ne01 ? as_uint4(vload16(block, weights)) : (uint4)0;
            uint4 lo = ((v & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
            uint4 hi = (((v >> 4) & 0x0f0f0f0fu) + 0x78787878u) ^ 0x80808080u;
            for (int j=0; j<4; ++j) {
                a[j][m] = as_char4(lo[j]);
                a[j+4][m] = as_char4(hi[j]);
            }
        }
#elif VEC
        if (tid < BM) {
            uchar16 v = row+m < ne01 ? vload16(block, weights) : (uchar16)0;
            for (int j = 0; j < 4; ++j) {
                uchar4 part = as_uchar4(as_uint4(v)[j]);
                a[j][m] = convert_char4(part & (uchar4)15) - (char)8;
                a[j+4][m] = convert_char4(part >> 4) - (char)8;
            }
        }
#else
""" + weight[j:] + "#endif\n"
act = src[b:c].replace("64", "BN").replace("col+m", "col+u").replace("[m]", "[u]")
src = src[:a] + weight + "        const int u = tid%BN;\n" + act + src[c:]
src = src.replace("a[8][BM], b[8][BN]", "a[8][BM+(VEC==4)], b[8][BN+(VEC==4)]")
if len(sys.argv) > 2:
    bm, bn, tm, tn, strip, vec = map(int, sys.argv[2:])
    wg = bm*bn//(tm*tn)
    src = "".join(f"#define {key} {value}\n" for key, value in
                  zip("BM BN TM TN STRIP VEC".split(), (bm, bn, tm, tn, strip, vec))) + src
    host = path.parent.parent / "ops/mul_mat.cpp"
    text = host.read_text()
    a = text.index("    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q4_0_f32_l4_lm;")
    b = text.index("    return true;", a)
    code = text[a:b].replace("nth0 = 256", f"nth0 = {wg}")
    code = code.replace("? nth0 : 64", f"? nth0 : {bm}").replace("CEIL_DIV(ne11, 64)", f"CEIL_DIV(ne11, {bn})")
    assert f"nth0 = {wg}" in code and f"CEIL_DIV(ne11, {bn})" in code
    host.write_text(text[:a]+code+text[b:])
path.write_text(src)
