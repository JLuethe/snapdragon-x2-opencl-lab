// Transpose 32-element Q4_0 blocks, preserving nibble order within a block.
// One 16x16 group stages a patch so both reads and writes span adjacent blocks.
kernel void lab_order(global const uchar16 *src, global const half *scales,
                      global uchar16 *dst, global half *out_scales, int blocks, int rows) {
    local uchar16 patch[16][17];
    local half ds[16][17];
    int x = get_local_id(0), y = get_local_id(1);
    int k = get_group_id(0)*16, r = get_group_id(1)*16;
    int from = (r+y)*blocks + k+x;
    patch[y][x] = src[from];
    ds[y][x] = scales[from];
    barrier(CLK_LOCAL_MEM_FENCE);
    int to = (k+y)*rows + r+x;
    dst[to] = patch[x][y];
    out_scales[to] = ds[x][y];
}
