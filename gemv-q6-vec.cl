// 16 rows per group. Eight lanes handle one output row, one per Q6_K block.
// Within a block the signed maximum uses the first index for tied magnitudes.
    if (ne00 == 2048 && ne01 == 128256 && ne1 == 1 && ne12 == 1 &&
        get_num_groups(2) == 1 && get_local_size(0) == 64 && get_local_size(1) == 2) {
        const int lane = get_local_id(0) + 64*get_local_id(1);
        const int row = get_group_id(0)*16 + lane/8;
        global float *x = (global float *)((global uchar *)src1 + offset1);
        global float *out = (global float *)((global uchar *)dst + offsetd);
        float peak = 0;
        float16 vals = vload16(lane, x);
        for (int j = 0; j < 16; ++j)
            if (fabs(vals[j]) > fabs(peak)) peak = vals[j];
        lab_peak[lane] = peak;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lane < 8) {
            float maxval = 0;
            for (int j = 0; j < 16; ++j) {
                float v = lab_peak[16*lane+j];
                if (fabs(v) > fabs(maxval)) maxval = v;
            }
            float inv = maxval != 0 ? lab_div(-127.0f, maxval) : 0;
            lab_d[lane] = maxval != 0 ? lab_div(1.0f, inv) : 0;
            lab_inv[lane] = inv;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        vstore16(convert_char16_rte(vals*lab_inv[lane/16]), lane, (local char *)lab_q);
        barrier(CLK_LOCAL_MEM_FENCE);
        int b = lane % 8;
        int block = row*8 + b;
        int sum = 0;
        for (int half_idx = 0; half_idx < 2; ++half_idx) {
            for (int j = 0; j < 2; ++j) {
                uchar16 hi = vload16(block*4 + half_idx*2 + j, src0_qh);
                uchar16 lo0 = vload16(block*8 + half_idx*4 + j, src0_ql);
                uchar16 lo1 = vload16(block*8 + half_idx*4 + j+2, src0_ql);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    int group = half_idx*8 + 2*i + j;
                    uchar16 lo = i%2 == 0 ? lo0 : lo1;
                    uchar16 v = ((lo >> (4*(i/2))) & (uchar)15) | (((hi >> (2*i)) & (uchar)3) << 4);
                    uint4 w = as_uint4(convert_char16(v) - (char)32);
                    uint4 q = vload4(b*16+group, (local uint *)lab_q);
                    int part = dot_4x8packed_ss_int(w.x,q.x) + dot_4x8packed_ss_int(w.y,q.y) +
                               dot_4x8packed_ss_int(w.z,q.z) + dot_4x8packed_ss_int(w.w,q.w);
                    sum += part * (int)src0_s[block*16+group];
                }
            }
        }
        lab_sum[lane] = sum;
        barrier(CLK_LOCAL_MEM_FENCE);
        if (b == 0) {
            float total = 0;
            for (int i=0; i<8; ++i)
                total = fma((float)src0_d[block+i]*lab_d[i], (float)lab_sum[lane+i], total);
            out[row] = total;
        }
        return;
    }
