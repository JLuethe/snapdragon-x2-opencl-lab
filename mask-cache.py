"""Relink the portable test module with one bounded mask per in-order submission thread."""
from pathlib import Path
import subprocess,shlex
base=Path('.lab/opencl-a1b437e1217a3452d2dcfd073f135da3ca791fa6').resolve()
unit=base/'portable/ggml/src/ggml-opencl/ops/flash_attn.cpp'
cwd=base/'portable-build/ggml/src/ggml-opencl'
target=Path('CMakeFiles/ggml-opencl.dir')
out=Path('.lab/mask-cache').resolve()
out.mkdir(exist_ok=True)
s=unit.read_text()
a=s.index('        temp_blk.data = clCreateBuffer(')
b=s.index('        cl_kernel kernel_blk',a)
s=s[:a]+'''        struct mask_slot {
            cl_command_queue queue = nullptr;
            cl_mem data = nullptr;
            ~mask_slot() {
                if (data) clReleaseMemObject(data);
                if (queue) clReleaseCommandQueue(queue);
            }
        };
        static thread_local mask_slot slot;
        if (slot.queue == nullptr && blk_size == 8) {
            cl_command_queue_properties props = 0;
            CL_CHECK(clGetCommandQueueInfo(backend_ctx->queue, CL_QUEUE_PROPERTIES, sizeof(props), &props, nullptr));
            if (!(props & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE)) {
                CL_CHECK(clRetainCommandQueue(backend_ctx->queue));
                slot.queue = backend_ctx->queue;
            }
        }
        if (slot.queue == backend_ctx->queue && blk_size == 8) {
            if (!slot.data) {
                slot.data = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, blk_size, nullptr, &err);
                CL_CHECK(err);
            }
            blk_buffer = slot.data;
        } else {
'''+''.join('    '+line for line in s[a:b].splitlines(True))+'''        }
''' +s[b:]
copy=out/'flash_attn.cpp'
copy.write_text(s)
flags=[]
for line in (cwd/target/'flags.make').read_text().splitlines():
    if line.startswith('CXX_'):flags.extend(shlex.split(line.split(' = ',1)[1]))
obj=out/'flash.o'
subprocess.run(['c++',*flags,'-I'+str(unit.parent),'-c',str(copy),'-o',str(obj)],cwd=cwd,check=True)
ld=shlex.split((cwd/target/'link.txt').read_text())
ld[ld.index(str(target/'ops/flash_attn.cpp.o'))]=str(obj)
ld[ld.index('-o')+1]=str(out/'libggml-opencl.so')
subprocess.run([x for x in ld if not x.startswith('-Wl,--dependency-file=')],cwd=cwd,check=True)
