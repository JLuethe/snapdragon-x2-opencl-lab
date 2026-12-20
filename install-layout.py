"""Keep an optional block-major view for immutable 2D Q4_0 projections only."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
header = root / "cl-common.h"
src = header.read_text()
pos = src.index("struct ggml_tensor_extra_cl_q4_0 {")
a = src.index("    cl_mem q =", pos)
src = src[:a] + """    cl_mem ordered_q = nullptr;
    cl_mem ordered_d = nullptr;
""" + src[a:]
b = src.index("        if (q != nullptr)", a)
header.write_text(src[:b] + """        if (ordered_q) {
            CL_CHECK(clReleaseMemObject(ordered_q));
            CL_CHECK(clReleaseMemObject(ordered_d));
            ordered_q = ordered_d = nullptr;
        }
""" + src[b:])
cvt = root / "kernels/cvt.cl"
cvt.write_text(cvt.read_text() + "\n" + Path("weight-order.cl").read_text())
repack = root / "repack.cpp"
src = repack.read_text()
a = src.index("        // transpose the weights and scales", src.index("        cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q4_0;"))
repack.write_text("#include <chrono>\n" + src[:a] + r"""
        // The originals remain valid for reads, vector products, and all other paths.
        if (tensor->ne[2] == 1 && tensor->ne[3] == 1 && tensor->ne[0] % 512 == 0 &&
            tensor->ne[1] % 16 == 0 && tensor->ne[0] <= 8192 && tensor->ne[1] <= 8192 &&
            size == ggml_nbytes(tensor) && offset == 0 && !strncmp(tensor->name, "blk.", 4) &&
            strstr(tensor->name, ".weight") && !strstr(tensor->name, "_exps")) {
            const auto begin = std::chrono::steady_clock::now();
            cl_program program;
            CL_CHECK(clGetKernelInfo(kernel, CL_KERNEL_PROGRAM, sizeof(program), &program, nullptr));
            cl_kernel order = clCreateKernel(program, "lab_order", &err);
            CL_CHECK(err);
            extra->ordered_q = clCreateBuffer(context, CL_MEM_READ_WRITE, size_q, nullptr, &err);
            CL_CHECK(err);
            extra->ordered_d = clCreateBuffer(context, CL_MEM_READ_WRITE, size_d, nullptr, &err);
            CL_CHECK(err);
            int blocks = tensor->ne[0]/32, rows = tensor->ne[1];
            CL_CHECK(clSetKernelArg(order, 0, sizeof(cl_mem), &extra->q));
            CL_CHECK(clSetKernelArg(order, 1, sizeof(cl_mem), &extra->d));
            CL_CHECK(clSetKernelArg(order, 2, sizeof(cl_mem), &extra->ordered_q));
            CL_CHECK(clSetKernelArg(order, 3, sizeof(cl_mem), &extra->ordered_d));
            CL_CHECK(clSetKernelArg(order, 4, sizeof(int), &blocks));
            CL_CHECK(clSetKernelArg(order, 5, sizeof(int), &rows));
            size_t grid[] = {(size_t)blocks, (size_t)rows}, group[] = {16,16};
            CL_CHECK(clEnqueueNDRangeKernel(queue, order, 2, nullptr, grid, group, 0, nullptr, &evt));
            CL_CHECK(clWaitForEvents(1, &evt));
            CL_CHECK(clReleaseEvent(evt));
            CL_CHECK(clReleaseKernel(order));
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now()-begin).count();
            GGML_LOG_INFO("ordered,%s,%zu,%.6f\n", tensor->name, size_q + size_d, ms);
        }

""" + src[a:])
host = root / "ops/mul_mat.cpp"
src = host.read_text()
a = src.index("    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q4_0_f32_l4_lm;")
b = src.index("    return true;", a)
code = src[a:b]
for arg in ("q","d"):
    code = code.replace(f"&extra0->{arg}));", f"ordered ? &extra0->ordered_{arg} : &extra0->{arg}));")
code = code.replace("&ne10)); // stride_a", "&row_stride)); // stride_a")
assert code.count("ordered ?") == 2 and "&row_stride" in code
host.write_text(src[:a] + """    const bool ordered = extra0->ordered_q && !src0->view_src && ne11 > 1;
    const int row_stride = ordered ? 0 : ne10;
""" + code + src[b:])
kernel = root / "kernels/mul_mm_q4_0_f32_l4_lm.cl"
src = kernel.read_text()
marker = "const int block = (plane*batch_stride_a + (row+m)*stride_a + k)/32;"
assert src.count(marker) == 1
kernel.write_text(src.replace(marker, """const int block = stride_a == 0 ? (k/32)*ne01 + row+m :
                          (plane*batch_stride_a + (row+m)*stride_a + k)/32;"""))
