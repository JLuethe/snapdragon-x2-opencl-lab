"""Specialize the non-SoA Q8_0 kernel and its independent signed-byte oracle."""
from pathlib import Path
import difflib,subprocess
d=Path('.lab/portable-q8')
d.mkdir(exist_ok=True)
path='ggml/src/ggml-opencl/kernels/mul_mv_q8_0_f32.cl'
pin='5ceda6dfc410503d493fb303e9ddb72e0b4ef6f5'
old=subprocess.check_output(['git','-C','.lab/stock','show',pin+':'+path],text=True)
i=old.index('    int r0 = get_group_id(0);')
j=old.rindex('\n}')
new=old[:i]+'''#if !defined(INTEL_GPU) && !defined(ADRENO_GPU) && defined(__opencl_c_subgroups)
    const uint lanes = sub_group_reduce_max(get_sub_group_local_id()) + 1;
    const int col = get_group_id(1), plane = get_group_id(2);
    const int z = plane % ne12, w = plane / ne12;
    global const float * y = (global const float *)(src1 + col*nb11 + z*nb12 + w*nb13);
    // The non-SoA host dispatch assigns eight rows to one workgroup.
    for (int t = get_sub_group_id(); t < 8; t += get_num_sub_groups()) {
        int row = get_group_id(0)*8 + t;
        if (row >= ne01) continue;
        global const block_q8_0 * a = (global const block_q8_0 *)
            (src0 + row*nb01 + (z/r2)*nb02 + (w/r3)*nb03);
        float acc = 0.0f;
        for (int b = get_sub_group_local_id(); b < nb; b += lanes) {
            float sum = 0.0f;
            for (int k = 0; k < QK8_0; ++k) sum += a[b].qs[k]*y[b*QK8_0 + k];
            acc += (float)a[b].d*sum;
        }
        float total = sub_group_reduce_add(acc);
        if (get_sub_group_local_id() == 0)
            ((global float *)dst)[((ulong)plane*ne1 + col)*ne0 + row] = total;
    }
#else
'''+old[i:j]+'''
#endif'''+old[j:]
(d/'kernel.cl').write_text(new)
Path('candidates/portable-q8.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),new.splitlines(True),'a/'+path,'b/'+path)).replace('\n \n','\n\n'))
s=Path('portable-mv.cpp').read_text()
def edit(a,b):
    global s
    assert s.count(a)==1,a
    s=s.replace(a,b)
edit('.lab/portable-mv.cl','.lab/portable-q8/kernel.cl')
edit('kernel_mul_mat_q4_0_f32','kernel_mul_mv_q8_0_f32')
edit('unsigned char q[16]','signed char q[32]')
edit('==18','==34')
edit('w.size()*18','w.size()*sizeof(Block)')
edit('(a.q[u%16]>>(u%32<16?0:4))&15','a.q[u%32]')
edit('(val-8)','val')
edit('for(int v:{k,m,2,k,4,m,n,2,1})add(v);','''add(k);add(m);
        cl_ulong stride=k/32*sizeof(Block);
        add(stride);add(stride*m);add(stride*m*2);add(4);
        add(cl_ulong(k*4));add(cl_ulong(k*n*4));add(cl_ulong(k*n*4*4));
        for(int v:{m,n,2,1})add(v);''')
edit('size_t global[]={wg*((m+3)/4),n,batches},local[]={wg,1,1};','size_t global[]={wg/2*((m+7)/8),n*2,batches},local[]={wg/2,2,1};')
s=s.replace('sizeof(wg),&wg','sizeof(shape),shape')
edit('for(size_t wg:{16,32,64,96,128,256}){','for(size_t wg:{16,32,64,96,128,256}){\n            size_t shape[]={wg/2,2,1};')
(d/'test.cpp').write_text(s)
