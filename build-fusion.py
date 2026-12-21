"""Relink the local q4pack module. All original objects and sources stay intact."""
from pathlib import Path
import shlex
import os
from upload_event import instrument
import subprocess
out=Path(os.environ.get('X2_MODULE_DIR','.lab/fanout-module/bin')).resolve()
out.mkdir(parents=True,exist_ok=False)
source=out/'rms-pack.cl'
subprocess.run(['python3','fuse-pack.py'],check=True,env=dict(os.environ,X2_PACK_SOURCE=str(source)))
kernel=source.read_text().split('#define SPLIT')[0]
kernel+=source.read_text().split('#undef SPLIT')[1]
kernel=kernel.replace('void rms_pack(global float *input, global float *gain, global char4 *out, int cols, int blocks) {','''void rms_pack(global float *input, global float *gain, global char4 *out, int cols, int blocks,
                  ulong oi,ulong og,global float *dst,ulong od,float eps) {
    input+=oi/4;
    gain+=og/4;
    dst+=od/4;''').replace('width,1.e-5f','width,eps').replace('peak = fmax(peak, fabs(x[j]));','peak = fmax(peak, fabs(x[j]));')
idx=kernel.index('kernel void rms_pack')
kernel=kernel[:idx]+kernel[idx:].replace('peak = fmax(peak, fabs(x[j]));','vstore4(x[j],j,dst+idx*32);\n        peak = fmax(peak, fabs(x[j]));')
assert 'vstore4' in kernel and 'ulong oi' in kernel
src=Path('.lab/q4pack-src/ggml/src/ggml-opencl').resolve()
cwd=Path('.lab/q4pack-module/ggml/src/ggml-opencl').resolve()
d=Path('CMakeFiles/ggml-opencl.dir')

flags=[]
for line in (cwd/d/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'):flags.extend(shlex.split(line.split(' = ',1)[1]))
ld=shlex.split((cwd/d/'link.txt').read_text())
for filename in ['ggml-opencl.cpp','ops/mul_mat.cpp','repack.cpp']:
    unit=src/filename
    s=unit.read_text()
    if filename=='repack.cpp':
        s=instrument(s)
    elif filename.startswith('ggml'):
        i=s.index('static ggml_status ggml_backend_opencl_graph_compute(')
        s=s[:i]+'''bool x2_fusion(ggml_backend_opencl_context *,ggml_tensor *,ggml_tensor *,ggml_tensor *);
void x2_clear(const ggml_tensor *);
'''+s[i:]
        i=s.index('    ggml_cl_pin_self pin;',i)
        s=s[:i]+'''    x2_clear(nullptr);
'''+Path('fusion-audit.h').read_text()+s[i:]
        i=s.index('        sync_with_other_backends(backend);',i)
        s=s[:i]+'''        x2_clear(node);
'''+s[i:]
        i=s.index('            ggml_opencl_op_rms_norm_fused(',i)
        s=s[:i]+'''            if (i+2<cgraph->n_nodes && x2_fusion(backend_ctx,node,cgraph->nodes[i+1],cgraph->nodes[i+2])) {
                i++;
                continue;
            }
'''+s[i:]
    else:
        i=s.index('static std::string')
        s=s[:i]+Path('fusion-check.h').read_text().replace('#pragma once','')+Path('fusion-slot.h').read_text().replace('LAB_SOURCE',kernel)+'''
bool x2_fusion(ggml_backend_opencl_context *ctx,ggml_tensor *a,ggml_tensor *b,ggml_tensor *c);
void x2_clear(const ggml_tensor *);
bool x2_fusion(ggml_backend_opencl_context *ctx,ggml_tensor *a,ggml_tensor *b,ggml_tensor *c){
    return fuse_projection(ctx,a,b,c);
}
void x2_clear(const ggml_tensor *t){
    auto &s=fp_state;
    if(t && t==s.consumer){
        if(t->src[1]!=s.activation || !s.key.allows(x2_key(s.activation),x2_span(t),false)) s.clear();
        return;
    }
    if(t && s.activation && s.uses>0 && s.uses<3 && t->op==GGML_OP_MUL_MAT &&
       t->src[1]==s.activation && t->src[0]->type==GGML_TYPE_Q4_0 && ggml_is_matrix(t->src[0]) &&
       t->src[0]->ne[0]==2048 && s.key.allows(x2_key(s.activation),x2_span(t),false)){
        s.consumer=t;
    } else s.clear();
}
'''+s[i:]
        for kind in ['0','1']:
            i=s.index('    cl_program program;',s.index('    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q4_'+kind+'_f32_l4_lm;'))
            j=s.index('    CL_CHECK(clReleaseKernel(pack));',i)+len('    CL_CHECK(clReleaseKernel(pack));')
            old=s[i:j].replace('    const cl_ulong zero_offset = 0;','').replace('cl_mem packed =','packed =')
            s=s[:i]+'''    cl_mem packed;
    const cl_ulong zero_offset=0;
    if(fp_state.consumer==dst && fp_state.buffer && fp_state.queue==backend_ctx->queue){
        packed=fp_state.buffer;
        CL_CHECK(clRetainMemObject(packed));
        ++fp_state.uses;
        fp_state.consumer=nullptr;
        static thread_local int count=0;
        if(count++<512) fprintf(stderr,"x2 consumed %d %s %d %d\\n",fp_state.uses,dst->name,ne00,ne11);
    } else {
'''+old+'\n    }\n'+s[j:]
    copy=out/unit.name
    copy.write_text(s)
    obj=out/(unit.name+'.o')
    subprocess.run(['c++',*flags,'-I'+str(unit.parent),'-c',str(copy),'-o',str(obj)],cwd=cwd,check=True)
    ld[ld.index(str(d/(filename+'.o')))]=str(obj)
ld[ld.index('-o')+1]=str(out/'libggml-opencl.so')
subprocess.run([a for a in ld if not a.startswith('-Wl,--dependency-file=')],cwd=cwd,check=True)
