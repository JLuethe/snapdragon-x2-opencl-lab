// One lane per output row with CPU Q8_0 rounding and sequential block FMAs.
    if (ne11 == 1) {
        int i = get_group_id(0)*WG + tid;
        if (i >= ne01) return;
        float sum = 0;
        global char4 *q = (global char4 *)input;
        for (int b = 0; b < ne00/32; ++b) {
            size_t block = ((size_t)plane*batch_stride_a + i*stride_a)/32 + b;
            size_t base = ((size_t)batch*(ne00/32) + b)*9;
            int dot_int = 0;
            for (int j=0; j<4; ++j) {
                uchar4 v = vload4(block*4+j, weights);
                char4 lo = convert_char4(v & (uchar4)15) - (char)8;
                char4 hi = convert_char4(v >> 4) - (char)8;
                dot_int += dot_4x8packed_ss_int(as_uint(lo), as_uint(q[base+j]));
                dot_int += dot_4x8packed_ss_int(as_uint(hi), as_uint(q[base+4+j]));
            }
            float d = convert_float(as_half2(q[base+8]).x);
            sum = fma((float)dot_int, (float)scales[block]*d, sum);
        }
        dst[i] = sum;
        return;
    }
