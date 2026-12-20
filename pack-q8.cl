// Store each 32-value activation block once for all 64-row GEMM tiles.
// Layout [batch][K/32][8 packed words + half2 metadata][column].
kernel void lab_pack(global uchar *src, ulong offset, global char4 *out, int cols, int blocks) {
    size_t idx = get_global_id(0);
    size_t column = idx / blocks;
    size_t base = ((column / cols) * blocks + idx % blocks)*9*cols + column % cols;
    global float *input = (global float *)(src+offset) + idx*32;
    float4 x[8], peak = 0;
    for (int j=0; j<8; ++j) {
        x[j] = vload4(j, input);
        peak = fmax(peak, fabs(x[j]));
    }
    float d = quotient(fmax(fmax(peak.x,peak.y),fmax(peak.z,peak.w)), 127.0f);
    float inv = d > 0 ? quotient(1.0f, d) : 0;
    int4 total = 0;
    for (int j=0; j<8; ++j) {
        int4 v = convert_int4_rte(x[j]*inv);
        out[base+j*cols] = convert_char4(v);
        total += v;
    }
    int sum = total.x+total.y+total.z+total.w;
    out[base+8*cols] = as_char4(convert_half2_rte((float2)(d,d*sum)));
}
