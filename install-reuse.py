"""Give the in-order backend queue one growing scratch allocation and two pack kernels."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
header = root / "cl-common.h"
host = root / "ops/mul_mat.cpp"
text = header.read_text()
def once(text, old, new):
    if text.count(old) != 1:
        raise ValueError(old)
    return text.replace(old, new)

text = once(text, "    cl_command_queue queue;", """    cl_command_queue queue;
    cl_mem lab_scratch = nullptr;
    size_t lab_capacity = 0;
    cl_kernel lab_pack[2] = {};
    size_t lab_packs = 0, lab_growth = 0;

    // Pack and its consumer are submitted together on this context's in-order queue.
    cl_mem lab_prepare(size_t bytes) {
        ++lab_packs;
        if (bytes > lab_capacity) {
            cl_command_queue_properties props;
            CL_CHECK(clGetCommandQueueInfo(queue, CL_QUEUE_PROPERTIES, sizeof(props), &props, nullptr));
            GGML_ASSERT(!(props & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE));
            cl_int err;
            cl_mem next = clCreateBuffer(context, CL_MEM_READ_WRITE, bytes, nullptr, &err);
            CL_CHECK(err);
            // Enqueued consumers retain the old object until completion.
            if (lab_scratch) CL_CHECK(clReleaseMemObject(lab_scratch));
            lab_scratch = next;
            lab_capacity = bytes;
            ++lab_growth;
        }
        return lab_scratch;
    }""")
marker = "    ~ggml_backend_opencl_context() {"
text = once(text, marker, marker + r"""
        if (lab_scratch) {
            GGML_LOG_INFO("lab_scratch,%zu,%zu,%zu\n", lab_packs, lab_growth, lab_capacity);
            CL_CHECK(clReleaseMemObject(lab_scratch));
        }
        for (auto k : lab_pack) if (k) CL_CHECK(clReleaseKernel(k));""")
header.write_text(text)
text = host.read_text()
for i in (0,1):
    start = text.index(f"    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q4_{i}_f32_l4_lm;")
    end = text.index("    return true;", start)
    code = text[start:end]
    a = code.index("    cl_program program;")
    b = code.index("    const int blocks")
    code = code[:a] + f"""    cl_kernel & pack = backend_ctx->lab_pack[{i}];
    if (!pack) {{
        cl_program program;
        CL_CHECK(clGetKernelInfo(kernel, CL_KERNEL_PROGRAM, sizeof(program), &program, nullptr));
        cl_int err;
        pack = clCreateKernel(program, "lab_pack", &err);
        CL_CHECK(err);
    }}
""" + code[b:]
    a = code.index("    cl_mem packed =")
    b = code.index("    CL_CHECK(clSetKernelArg(pack,",a)
    code = code[:a] + "    cl_mem packed = backend_ctx->lab_prepare(count * 36);\n" + code[b:]
    for line in ("    CL_CHECK(clReleaseKernel(pack));\n", "    CL_CHECK(clReleaseMemObject(packed));\n"):
        code = once(code, line, "")
    text = text[:start] + code + text[end:]
host.write_text(text)
