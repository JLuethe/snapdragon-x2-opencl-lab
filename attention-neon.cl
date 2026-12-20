// Match the 64-key CPU tile and NEON exponential in ggml-cpu/vec.h (LICENSE.llama.cpp).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL FP_CONTRACT OFF
inline float lab_exp(float x) {
    if (x < -87.0f) return exp(x);
    float z = fma(x, 0x1.715476p+0f, 0x1.8p23f);
    float n = z - 0x1.8p23f;
    float b = fma(-n, 0x1.7f7d1cp-20f, fma(-n, 0x1.62e4p-1f, x));
    float u = b*b;
    float k = as_float((as_uint(z) << 23) + 0x3f800000u);
    float lo = fma(0x1.555e66p-3f, b, 0x1.fffdb6p-2f);
    float hi = fma(0x1.0e4020p-7f, b, 0x1.573e2ep-5f);
    float j = fma(fma(hi, u, lo), u, 0x1.ffffecp-1f*b);
    return fma(k, j, k);
}

// One checked 64-lane subgroup per (query, head). Each lane owns a score
// and one output dimension. No score matrix is materialized in global memory.
kernel void lab_attention(global const uchar *Q, ulong oq, ulong sq, ulong hq,
                          global const uchar *K, ulong ok, ulong sk, ulong hk,
                          global const uchar *V, ulong ov, ulong sv, ulong hv,
                          global const uchar *M, ulong om, ulong sm,
                          global uchar *O, ulong oo, ulong so, ulong ho,
                          int keys, int variant, int first_query) {
    int d = get_local_id(0), t = first_query + get_group_id(0), h = get_group_id(1);
    global const float *q = (global const float *)(Q+oq+t*sq+h*hq);
    global const half *mask = (global const half *)(M+om+t*sm);
    global float *out = (global float *)(O+oo+t*so+h*ho);
    local float weights[64];
    float peak = -INFINITY, sum = 0, value = 0;
    for (int base=0; base<keys; base+=64) {
        float bias = (float)mask[base+d];
        if (sub_group_all(bias == -INFINITY)) continue;
        global const half *k = (global const half *)(K+ok+(base+d)*sk+(h/4)*hk);
#ifdef LAB_STREAM
        float dot = 0, alt = 0;
        // Fetch contiguous dimensions together. Preserve scalar accumulation order.
        for (int j=0; j<64; j+=8) {
            float8 a = vload8(j/8, q);
            float8 b = convert_float8(vload8(j/8, k));
            dot = fma(a.s0,b.s0,dot);
            dot = fma(a.s1,b.s1,dot);
            dot = fma(a.s2,b.s2,dot);
            dot = fma(a.s3,b.s3,dot);
            dot = fma(a.s4,b.s4,dot);
            dot = fma(a.s5,b.s5,dot);
            dot = fma(a.s6,b.s6,dot);
            dot = fma(a.s7,b.s7,dot);
        }
#else
        float dot = 0, alt = 0;
        for (int j=0; j<64; j+=2) {
            dot = fma(q[j], (float)k[j], dot);
            if (variant == 1) alt = fma(q[j+1], (float)k[j+1], alt);
            else dot = fma(q[j+1], (float)k[j+1], dot);
        }
#endif
        float score = (dot+alt)*0.125f + bias;
        float next = fmax(peak, sub_group_reduce_max(score));
        if (next > peak) {
            float factor = variant != 0 ? exp(peak-next) : lab_rescale(peak-next);
            sum *= factor;
            value *= factor;
            peak = next;
        }
        weights[d] = variant == 2 ? exp(score-peak) : lab_exp(score-peak);
        barrier(CLK_LOCAL_MEM_FENCE);
        // vaddvq_f32 followed by a wider scalar sum. Preserve residual bits
        // across the 16 additions, then round once at the tile boundary.
        float error = 0, partial = 0;
        for (int i=0; i<64; i+=4) {
            float inc = (weights[i]+weights[i+1]) + (weights[i+2]+weights[i+3]);
            float s = sum + inc, b = s - sum;
            error += (sum-(s-b)) + (inc-b);
            sum = s;
        }
        if (variant != 3) sum += error;
#ifdef LAB_STREAM
        for (int i=0; i<64; i+=4) {
            global const uchar *v = V+ov+(base+i)*sv+(h/4)*hv;
            float a = (float)((global const half *)v)[d];
            float b = (float)((global const half *)(v+sv))[d];
            float c = (float)((global const half *)(v+2*sv))[d];
            float e = (float)((global const half *)(v+3*sv))[d];
            value = fma(weights[i], a, value);
            value = fma(weights[i+1], b, value);
            value = fma(weights[i+2], c, value);
            value = fma(weights[i+3], e, value);
        }
#else
        for (int i=0; i<64; ++i) {
            global const half *v = (global const half *)(V+ov+(base+i)*sv+(h/4)*hv);
            if (variant == 4) partial = fma(weights[i], (float)v[d], partial);
            else value = fma(weights[i], (float)v[d], value);
        }
        value += partial;
#endif
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    float r = sum == 0 ? 0 : 1.0f/sum;
    out[d] = value*fma(fma(-r,sum,1.0f),r,r);
}
