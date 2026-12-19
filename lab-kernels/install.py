"""Install local experimental kernels in a disposable copy of the guarded module."""

from pathlib import Path

root = Path(".lab/lab-src/ggml/src/ggml-opencl")


def edit(file, target, replacement):
    path = root / file
    data = path.read_text()
    if data.count(target) != 1:
        raise RuntimeError(f"Unexpected source {file}: {target}")
    path.write_text(data.replace(target, replacement))


with (root / "kernels/mul_mat_id_utils.cl").open("a") as file:
    file.write(Path("lab-kernels/routed.cl").read_text())
edit(
    "ops.h",
    "    cl_kernel kernel_moe_zero_dst;",
    "    cl_kernel lab_routed = nullptr;\n    cl_kernel kernel_moe_zero_dst;",
)
edit(
    "ops/mul_mat_id.cpp",
    "        CL_CHECK((backend_ctx->mul_mat_id.kernel_moe_zero_dst =",
    """        CL_CHECK((backend_ctx->mul_mat_id.lab_routed = clCreateKernel(prog, "lab_routed", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_moe_zero_dst =""",
)
edit(
    "ops/mul_mat_id.cpp",
    "    // The matmul kernels only write",
    Path("lab-kernels/routed.inc").read_text() + "\n    // The matmul kernels only write",
)
edit(
    "ggml-opencl.cpp",
    "            // q4_0, q8_0 and mxfp4 have general",
    """            if (backend_ctx->portable_adreno && (op->src[0]->type == GGML_TYPE_Q4_K ||
                op->src[0]->type == GGML_TYPE_Q5_K || op->src[0]->type == GGML_TYPE_Q6_K ||
                op->src[0]->type == GGML_TYPE_IQ4_XS || op->src[0]->type == GGML_TYPE_Q5_0)) {
                return op->src[1]->type == GGML_TYPE_F32 && op->src[2]->type == GGML_TYPE_I32 &&
                       op->src[0]->ne[0] % (op->src[0]->type == GGML_TYPE_Q5_0 ? 32 : 256) == 0 && op->src[0]->view_offs == 0 &&
                       op->src[0]->ne[3] == 1 && op->src[1]->ne[3] == 1 &&
                       ggml_is_contiguous(op->src[0]) && op->src[1]->nb[0] == 4 &&
                       op->src[2]->nb[0] == 4 && op->nb[0] == 4;
            }
            // q4_0, q8_0 and mxfp4 have general""",
)
# Each thread still covers 32 outputs. Spread successive lanes across rows.
k = "kernels/mul_mm_q4_0_f32_l4_lm.cl"
for a, b in [
    ("th_r * TM + j", "th_r + j*(BM/TM)"),
    ("th_c * TN + j", "th_c + j*(BN/TN)"),
    ("ir * BM + th_r * TM", "ir * BM + th_r"),
    ("ic * BN + th_c * TN", "ic * BN + th_c"),
]:
    edit(k, a, b)
p = root / k
p.write_text(
    p.read_text()
    .replace("dr + cr", "dr + cr*(BM/TM)")
    .replace("dc + cc", "dc + cc*(BN/TN)")
)
edit(
    "ggml-opencl.cpp",
    "// check if device should be accepted",
    Path("lab-kernels/width.inc").read_text() + "\n// check if device should be accepted",
)
edit(
    "ggml-opencl.cpp",
    "    // Rusticl advertises core subgroups",
    """    if (dev_ctx->platform_name == "rusticl" && dev_ctx->gpu_family == GPU_FAMILY::ADRENO &&
        (dev_ctx->device_name.find("X2-90") == std::string::npos ||
         !strstr(ext_buffer.data(), "cl_khr_subgroup_shuffle") || !lab_width_supported(dev_ctx->device))) {
        GGML_LOG_WARN("ggml_opencl: incompatible Rusticl subgroup configuration, declining GPU\\n");
        return false;
    }

    // Rusticl advertises core subgroups""",
)
edit(
    "ggml-opencl.cpp",
    "        size_t bytes = 0;\n        const auto query = CL_DEVICE_OPENCL_C_FEATURES;",
    """        cl_uint maximum = 0;
        subgroups = clGetDeviceInfo(dev_ctx->device, CL_DEVICE_MAX_NUM_SUB_GROUPS, sizeof(maximum),
                                    &maximum, nullptr) == CL_SUCCESS && maximum != 0;
        size_t bytes = 0;
        const auto query = CL_DEVICE_OPENCL_C_FEATURES;""",
)
