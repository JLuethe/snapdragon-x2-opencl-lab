"""Produce a Rusticl core subgroup fallback against the pinned upstream tree."""
from pathlib import Path
import subprocess
import difflib
path='ggml/src/ggml-opencl/kernels/mul_mv_q4_0_f32.cl'
sha='6a72ead8115d17ffe8d37bd32d49cd1135548f96'
old=subprocess.check_output(['git','--git-dir=.lab/upstream-ci/mirror.git','show',sha+':'+path],text=True)
start=old.index('    const ulong nb = ne00/QK4_0;')
end=old.index('\n}',start)
new=old[:start]+'''#if !defined(INTEL_GPU) && !defined(ADRENO_GPU) && defined(__opencl_c_subgroups)
    // The host dispatches four rows per group. All lanes of a subgroup
    // take the same row and participate in the reduction, including tails.
    const int blocks = ne00 / QK4_0;
    const int batch = get_group_id(2);
    const int col = get_group_id(1);
    const int plane = (batch%ne12/r2) + (batch/ne12/r3)*ne02;
    global const float * y = src1 + (ulong)col*ne10 + (ulong)batch*ne00*ne1;
    const uint active_lanes = sub_group_reduce_max(get_sub_group_local_id()) + 1;
    for (int j = get_sub_group_id(); j < 4; j += get_num_sub_groups()) {
        int row = get_group_id(0)*4 + j;
        if (row >= ne01) continue;
        global const struct block_q4_0 * w = (global const struct block_q4_0 *)src0 +
                                             ((ulong)plane*ne01 + row)*blocks;
        float acc = 0;
        for (int b = get_sub_group_local_id(); b < blocks; b += active_lanes) {
            float dot = 0;
            for (int k = 0; k < 16; k++) {
                int v = w[b].qs[k];
                dot += ((v & 15)-8)*y[b*32+k] + ((v>>4)-8)*y[b*32+16+k];
            }
            acc += (float)w[b].d*dot;
        }
        float total = sub_group_reduce_add(acc);
        if (get_sub_group_local_id()==0)
            dst[((ulong)batch*ne1+col)*ne0+row] = total;
    }
#else
'''+old[start:end]+'''
#endif'''+old[end:]
Path('.lab/portable-mv.cl').write_text(new)
Path('candidates/portable-mv.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),'a/'+path,'b/'+path)))
