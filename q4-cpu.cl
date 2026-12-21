// Prefill GEMM. Host dispatch must match the workgroup geometry.
#ifndef TM
#define TM 4
#define TN 8
#endif
#define WG (4096/(TM*TN))
#if (64 % TM) || (64 % TN) || WG < 64 || WG > 256
#error Invalid tile
#endif
// Both formats reduce a 32-element integer dot before applying the block scales.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Correct the first quotient with its fused residual on devices with approximate division.
inline float quotient(float x, float y) {
    float q = x/y;
    return fma(fma(-q, y, x), 1.0f/y, q);
}

#if Q4_AFFINE
kernel void kernel_mul_mm_q4_1_f32_l4_lm(
#else
kernel void kernel_mul_mm_q4_0_f32_l4_lm(
#endif
    global uchar *weights, global half *scales,
#if Q4_AFFINE
    global half *minimum,
#endif
    global float *input, ulong offset1, global float *dst, ulong offsetd,
    int ne00, int ne01, int ne02, int ne11, int ne12,
    int stride_a, int stride_b, int stride_d,
    int batch_stride_a, int batch_stride_b, int batch_stride_d, int r2, int r3) {
    const int tid = get_local_id(0), batch = get_global_id(2);
    const int plane = (batch/ne12/r3)*ne02 + (batch%ne12)/r2;
    const int row = 64*get_group_id(0), col = 64*get_group_id(1);
    const int mr = (tid%(64/TM))*TM, nc = (tid/(64/TM))*TN;
    input = (global float *)((global uchar *)input + offset1) + batch*batch_stride_b;
    dst = (global float *)((global uchar *)dst + offsetd) + batch*batch_stride_d;
#ifdef LAB_PAD
    local char4 a[8][65], b[8][65];
#else
    local char4 a[8][64], b[8][64];
#endif
    local float da[64], db[64];
    float acc[TN][TM] = {0};
#if Q4_AFFINE
    local float mins[64], sums[64];
    float bias[TN][TM] = {0};
#endif
    for (int k=0; k<ne00; k+=32) {
        const int m = tid%64;
        const int block = (plane*batch_stride_a + (row+m)*stride_a + k)/32;
        if (tid < 64) {
            da[m] = row+m < ne01 ? (float)scales[block] : 0;
#if Q4_AFFINE
            mins[m] = row+m < ne01 ? (float)minimum[block] : 0;
#endif
        }
        for (int j=tid/64; j<4; j+=WG/64) {
            const uchar4 packed = row+m < ne01 ? vload4(block*4+j, weights) : (uchar4)0;
            const char zero = Q4_AFFINE ? 0 : 8;
            a[j][m] = convert_char4(packed & (uchar4)15) - zero;
            a[j+4][m] = convert_char4(packed >> 4) - zero;
        }
        if (tid < 64) {
            float4 x[8], peak = 0;
            for (int j=0; j<8; ++j) {
                x[j] = col+m < ne11 ? vload4(j, input+(col+m)*stride_b+k) : (float4)0;
                peak = fmax(peak, fabs(x[j]));
            }
            const float d = quotient(fmax(fmax(peak.x,peak.y),fmax(peak.z,peak.w)), 127.0f);
            const float inv = d > 0 ? quotient(1.0f, d) : 0;
            db[m] = convert_float(convert_half_rte(d));
            int4 total = 0;
            for (int j=0; j<8; ++j) {
                int4 v = convert_int4_rte(x[j]*inv);
                b[j][m] = convert_char4(v);
                total += v;
            }
            int sum = total.x+total.y+total.z+total.w;
#if Q4_AFFINE
            sums[m] = convert_float(convert_half_rte(d*sum));
#endif
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        int dots[TN][TM] = {0};
        for (int j=0; j<8; ++j)
            for (int c=0; c<TN; ++c)
                for (int r=0; r<TM; ++r)
#if defined(PACKED) && defined(__opencl_c_integer_dot_product_input_4x8bit_packed)
                    dots[c][r] += dot_4x8packed_ss_int(as_uint(a[j][mr+r]), as_uint(b[j][nc+c]));
#elif defined(__opencl_c_integer_dot_product_input_4x8bit)
                    dots[c][r] += dot(a[j][mr+r], b[j][nc+c]);
#else
                    dots[c][r] += (int)dot(convert_float4(a[j][mr+r]), convert_float4(b[j][nc+c]));
#endif
        for (int c=0; c<TN; ++c)
            for (int r=0; r<TM; ++r) {
                acc[c][r] = fma((float)dots[c][r], da[mr+r]*db[nc+c], acc[c][r]);
#if Q4_AFFINE
                bias[c][r] += mins[mr+r]*sums[nc+c];
#endif
            }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int c=0; c<TN; ++c)
        for (int r=0; r<TM; ++r)
            if (col+nc+c < ne11 && row+mr+r < ne01) {
                float value = acc[c][r];
#if Q4_AFFINE
                value += bias[c][r];
#endif
                dst[(col+nc+c)*stride_d+row+mr+r] = value;
            }
}
