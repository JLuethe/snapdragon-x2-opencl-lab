
#pragma OPENCL EXTENSION cl_khr_fp16 : enable

// Generic split-buffer layout only. One workgroup per output element.
constant char iq_levels[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
kernel void lab_routed(
    global const uchar * q, global const uchar * high, global const uchar * scales,
    global const half * d, global const half * mins, global const char * x,
    global const char * ids, global char * y, ulong ox, ulong oi, ulong oy,
    ulong sx, ulong tx, ulong si, ulong sy, ulong ty,
    int K, int M, int channels, int experts, int format) {
    int row = get_group_id(0), slot = get_group_id(1), token = get_group_id(2);
    int expert = ((global const int *)(ids + oi + token*si))[slot];
    global float * out = (global float *)(y + oy + token*ty + slot*sy);
    int lane = get_local_id(0);
    if (expert < 0 || expert >= experts) {
        if (!lane) out[row] = 0;
        return;
    }
    global const float * a = (global const float *)(x + ox + token*tx + (slot % channels)*sx);
    size_t base = ((size_t)expert*M + row)*(K/256);
    float sum = 0;
    for (int k = lane; k < K; k += 64) {
        size_t b = base + k/256;
        int i = k%256, g = i/32, j = i%32;
        float w;
        if (format == 50) {
            size_t block = ((size_t)expert*M + row)*(K/32) + k/32;
            int lo = (q[block*16 + j%16] >> (4*(j/16))) & 15;
            int hi = (((global const uint *)high)[block] >> j) & 1;
            w = (float)d[block] * (lo + 16*hi - 16);
        } else if (format == 6) {
            int part = i/128, quarter = (i%128)/32;
            int lo = (q[b*128 + part*64 + (quarter%2)*32 + j] >> (4*(quarter/2))) & 15;
            int hi = (high[b*64 + part*32 + j] >> (2*quarter)) & 3;
            w = (float)d[b] * ((global const char *)scales)[b*16+i/16] * (lo + 16*hi - 32);
        } else if (format == 8) {
            int code = (q[b*128 + g*16 + j%16] >> (4*(j/16))) & 15;
            int sl = (scales[b*4 + g/2] >> (4*(g%2))) & 15;
            int sh = (((global const ushort *)high)[b] >> (2*g)) & 3;
            w = (float)d[b] * (sl + 16*sh - 32) * iq_levels[code];
        } else {
            global const uchar * s = scales + b*12;
            int sc = g<4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
            int mn = g<4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
            int v = (q[b*128 + (g/2)*32 + j] >> (4*(g%2))) & 15;
            if (format == 5) v += ((high[b*32+j] >> g)&1)*16;
            w = (float)d[b]*sc*v - (float)mins[b]*mn;
        }
        sum += w*a[k];
    }
    local float partial[64];
    partial[lane] = sum;
    for (int stride=32; stride; stride/=2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < stride) partial[lane] += partial[lane+stride];
    }
    if (!lane) out[row] = partial[0];
}
