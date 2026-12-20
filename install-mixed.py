"""Use unsigned Q4 nibbles and signed packed activations on the X2 Q4_0 batched path."""
from pathlib import Path
import sys

path = Path(sys.argv[1])
src = path.read_text()
a = src.index("    local char4 a[8][BM]")
b = src.index("    local float da[BM]", a)
src = src[:a] + """    local uint a[8][BM], b[8][BN];
    local int correction[BN];
""" + src[b:]
a = src.index("#if VEC")
b = src.index("        const int u = tid%BN;", a)
src = src[:a] + """        if (tid < BM) {
            uint4 packed = row+m < ne01 ? as_uint4(vload16(block, weights)) : (uint4)0;
            for (int j=0; j<4; ++j) {
                a[j][m] = packed[j] & 0x0f0f0f0fu;
                a[j+4][m] = (packed[j] >> 4) & 0x0f0f0f0fu;
            }
        }
""" + src[b:]
a = src.index("            half2 meta =")
b = src.index("        for (int c=0; c<TN; ++c)\n            for (int r=0; r<TM; ++r) {", a)
src = src[:a] + """            uint meta = col+u < ne11 ? as_uint(q[base+8*ne11]) : 0;
            db[u] = (float)as_half2(meta).x;
            correction[u] = -8*(int)as_short2(meta).y;
        }
        for (int j=tid/BN; j<8; j+=WG/BN)
            b[j][u] = col+u < ne11 ? as_uint(q[base+j*ne11]) : 0;
        barrier(CLK_LOCAL_MEM_FENCE);
        int dots[TN][TM];
        for (int c=0; c<TN; ++c)
            for (int r=0; r<TM; ++r)
                dots[c][r] = correction[nc+c];
        for (int j=0; j<8; ++j)
            for (int c=0; c<TN; ++c)
                for (int r=0; r<TM; ++r)
                    dots[c][r] += dot_4x8packed_us_int(a[j][mr+r], b[j][nc+c]);
""" + src[b:]
old = "as_char4(convert_half2_rte((float2)(d,d*sum)))"
assert old in src and "#define STRIP 0" in src and "#define Q4_AFFINE 0" in src
path.write_text(src.replace(old, "as_char4((short2)(as_short(convert_half_rte(d)), (short)sum))"))
