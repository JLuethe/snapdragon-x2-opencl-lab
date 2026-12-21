"""Compile extracted patched statements against a checking OpenCL enqueue stub."""
from pathlib import Path
import os
import shutil
import subprocess
import sys

out = Path(sys.argv[2]).resolve()
source = Path(sys.argv[1])/'snapshot'
root = out/'tree'
shutil.copytree(source,root)
base = root/'ggml/src/ggml-opencl'
for patch in ['submissions/moe/change.patch','submissions/workgroups/change.patch',
              'candidates/portable-mv.patch','candidates/portable-q8.patch']:
    subprocess.run(['git','apply',str(Path(patch).resolve())],cwd=root,check=True,
                   env=dict(os.environ,GIT_CEILING_DIRECTORIES=str(out)))
for name,dest in [('q4_0','portable-mv.cl'),('q8_0','portable-q8/kernel.cl')]:
    target=out/'.lab'/dest
    target.parent.mkdir(exist_ok=True,parents=True)
    shutil.copyfile(base/f'kernels/mul_mv_{name}_f32.cl',target)
s=(base/'repack.cpp').read_text()
assert s.count('convert_blocks(queue, kernel, tensor);')==9
fn=s[s.index('static void convert_blocks('):s.index('void ggml_cl_load_kernels_repack(')]
line,=[x for x in (base/'ops/mul_mat_id.cpp').read_text().splitlines() if 'const int r2 =' in x]
probe=out/'probe.cpp'
probe.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cstddef>
using cl_command_queue=int;
using cl_kernel=int;
using cl_event=int;
struct ggml_tensor {int type; size_t elements;};
size_t ggml_nelements(const ggml_tensor *t){return t->elements;}
size_t ggml_blck_size(int){return 32;}
size_t expected;
int state;
#define CL_CHECK(call) assert((call)==0)
int clEnqueueNDRangeKernel(int,int,int dim,const size_t *off,const size_t *g,const size_t *l,
                           int count,const int *events,int *evt){
    assert(!state && !off && dim==3 && g[0]==expected && g[1]==1 && g[2]==1);
    assert(!count && !events && evt);
    if(expected%64) assert(!l);
    else assert(l && l[0]==64 && l[1]==1 && l[2]==1);
    *evt=42;state=1;return 0;
}
int clWaitForEvents(int n,int *e){assert(state==1 && n==1 && *e==42);state=2;return 0;}
int clReleaseEvent(int e){assert(state==2 && e==42);state=3;return 0;}
"""+fn+"""
int main(){
    for(expected=1;expected<=1024;++expected){
        state=0;
        ggml_tensor t{0,32*expected};
        convert_blocks(0,0,&t);
        assert(state==3);
    }
    for(int ne02=1;ne02<=512;ne02*=2)for(int ne12=1;ne12<=1024;ne12++){
"""+line+"""
        assert(r2>=1 && (ne12<ne02?r2==1:r2==ne12/ne02));
    }
}
""")
subprocess.run(['c++','-std=c++17','-Wall','-Wextra',str(probe),'-o',str(out/'probe')],check=True)
subprocess.run([str(out/'probe')],check=True)
print('Passed 1024 launch shapes, 10240 broadcast divisors')
