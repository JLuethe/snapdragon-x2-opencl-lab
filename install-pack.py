"""Split activation quantization out of the Q4 GEMM on the lab's in-order queue."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
host = root / "ops/mul_mat.cpp"
text = host.read_text()
for affine in (0, 1):
    name = f"mul_mm_q4_{affine}_f32_l4_lm"
    path = root / f"kernels/{name}.cl"
    src = path.read_text()
    start = src.index("        if (tid < 64) {\n            float4 x")
    end = src.index("        barrier", start)
    path.write_text(src[:start] + """
        size_t base = (((size_t)batch*ne00+k)/32)*9*ne11 + col+m;
        global char4 *q = (global char4 *)input;
        if (tid < 64) {
            half2 meta = col+m < ne11 ? as_half2(q[base+8*ne11]) : (half2)0;
            db[m] = (float)meta.x;
#if Q4_AFFINE
            sums[m] = (float)meta.y;
#endif
        }
        for (int j=tid/64; j<8; j+=WG/64)
            b[j][m] = col+m < ne11 ? q[base+j*ne11] : (char4)0;
""" + src[end:] + "\n" + Path("pack-q8.cl").read_text())
    # The packed buffer already includes its batch index.
    src = path.read_text().replace(" + batch*batch_stride_b;", ";")
    path.write_text(src)
    start = text.index(f"    cl_kernel kernel = backend_ctx->mul_mat.kernel_{name};")
    end = text.index("    return true;", start)
    code = text[start:end]
    assert code.count("&extra1->data_device") == code.count("&offset1") == 1
    code = code.replace("&extra1->data_device", "&packed").replace("&offset1", "&zero_offset")
    pos = code.index("    CL_CHECK(clSetKernelArg")
    code = code[:pos] + """    cl_program program;
    CL_CHECK(clGetKernelInfo(kernel, CL_KERNEL_PROGRAM, sizeof(program), &program, nullptr));
    cl_int err;
    cl_kernel pack = clCreateKernel(program, "lab_pack", &err);
    CL_CHECK(err);
    const int blocks = ne00 / 32;
    const size_t count = (size_t)blocks * ne11 * ne12 * ne13;
    const cl_ulong zero_offset = 0;
    cl_mem packed = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, count * 36, nullptr, &err);
    CL_CHECK(err);
    CL_CHECK(clSetKernelArg(pack, 0, sizeof(cl_mem), &extra1->data_device));
    CL_CHECK(clSetKernelArg(pack, 1, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(pack, 2, sizeof(cl_mem), &packed));
    CL_CHECK(clSetKernelArg(pack, 3, sizeof(int), &ne11));
    CL_CHECK(clSetKernelArg(pack, 4, sizeof(int), &blocks));
    CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, pack, 1, nullptr, &count, nullptr, 0, nullptr, nullptr));
    CL_CHECK(clReleaseKernel(pack));

""" + code[pos:] + "    CL_CHECK(clReleaseMemObject(packed));\n"
    text = text[:start] + code + text[end:]
host.write_text(text)
