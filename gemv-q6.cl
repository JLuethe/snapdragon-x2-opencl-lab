// X2 lab output projection. One 128-thread group shares a quantized activation row.
    if (ne00 == 2048 && ne01 == 128256 && ne1 == 1 && ne12 == 1 &&
        get_num_groups(2) == 1 && get_local_size(0) == 64 && get_local_size(1) == 2) {
        const int lane = get_local_id(0) + 64*get_local_id(1);
        const int row = get_group_id(0)*128 + lane;
        global float *x = (global float *)((global uchar *)src1 + offset1);
        global float *out = (global float *)((global uchar *)dst + offsetd);
        if (lane < 8) {
            float peak = 0;
            for (int j = 0; j < 256; ++j) {
                float v = x[256*lane + j];
                if (fabs(v) > fabs(peak)) peak = v;
            }
            float inv = peak != 0 ? lab_div(-127.0f, peak) : 0;
            lab_d[lane] = peak != 0 ? lab_div(1.0f, inv) : 0;
            lab_inv[lane] = inv;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int j = lane; j < 512; j += 128)
            lab_q[j] = convert_char4_rte(vload4(j, x) * lab_inv[j/64]);
        barrier(CLK_LOCAL_MEM_FENCE);
        float total = 0;
        for (int b = 0; b < 8; ++b) {
            const int block = row*8 + b;
            int sum = 0;
            for (int s = 0; s < 16; ++s) {
                int part = 0;
                for (int j = 0; j < 4; ++j) {
                    int i = s*4+j;
                    uchar4 lo = vload4(block*32 + (i/32)*16 + i%16, src0_ql);
                    uchar4 hi = vload4(block*16 + (i/32)*8 + i%8, src0_qh);
                    uchar4 q = ((lo >> ((i/16%2)*4)) & (uchar)15) | (((hi >> ((i/8%4)*2)) & (uchar)3) << 4);
                    char4 w = convert_char4(q) - (char)32;
                    part += dot_4x8packed_ss_int(as_uint(w), as_uint(lab_q[b*64+i]));
                }
                sum += part * (int)src0_s[block*16+s];
            }
            total = fma((float)src0_d[block] * lab_d[b], (float)sum, total);
        }
        out[row] = total;
        return;
    }
