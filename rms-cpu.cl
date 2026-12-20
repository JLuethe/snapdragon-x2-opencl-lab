// Rusticl X2 has no double support. Keep a second float for lost low bits.
// The CPU also rounds each square to float before widening the reduction.
#pragma OPENCL FP_CONTRACT OFF
inline float2 lab_add(float2 a, float2 b) {
    float hi = a.x + b.x;
    float t = hi - a.x;
    float low = ((a.x - (hi - t)) + (b.x - t)) + (a.y + b.y);
    float s = hi + low;
    return (float2)(s, low - (s - hi));
}

inline float lab_rms_scale(global const float *x, int width, float eps,
                           local float2 *partial) {
    int lane = get_local_id(0);
    int size = get_local_size(0);
    float2 acc = 0;
    for (int i = lane; i < width; i += size) {
        float v = x[i];
        acc = lab_add(acc, (float2)(v * v, 0));
    }
    partial[lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int active = size; active > 1; active = (active + 1)/2) {
        if (lane < active/2) {
            partial[lane] = lab_add(partial[lane], partial[lane + (active+1)/2]);
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) {
        float mean = (partial[0].x + partial[0].y) / width;
        float a = mean + eps;
        // Match the CPU's separate sqrt and reciprocal rounding.
        float root = sqrt(a);
        if (a > 0 && isfinite(a)) root = fma(fma(-root, root, a), 0.5f/root, root);
        float scale = 1.0f/root;
        if (root > 0 && isfinite(root)) scale = fma(fma(-root, scale, 1.0f), scale, scale);
        partial[0].x = scale;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    return partial[0].x;
}
