// Based on ggml_v_expf and ggml_v_silu in ggml-cpu/vec.h (see LICENSE.llama.cpp).
// Match the Arm NEON evaluation order for finite gate inputs in the normal range.
inline float lab_silu(float x) {
    const float z = fma(-x, 0x1.715476p+0f, 0x1.8p23f);
    const float n = z - 0x1.8p23f;
    if (fabs(n) > 126.0f) return x / (1.0f + exp(-x));
    const float b = fma(-n, 0x1.7f7d1cp-20f, fma(-n, 0x1.62e4p-1f, -x));
    const float u = b*b;
    const float k = as_float((as_uint(z) << 23) + 0x3f800000u);
    const float lo = fma(0x1.555e66p-3f, b, 0x1.fffdb6p-2f);
    const float hi = fma(0x1.0e4020p-7f, b, 0x1.573e2ep-5f);
    const float j = fma(fma(hi, u, lo), u, 0x1.ffffecp-1f*b);
    const float den = 1.0f + fma(k, j, k);
    const float q = x/den;
    return fma(fma(-q, den, x), 1.0f/den, q);
}
