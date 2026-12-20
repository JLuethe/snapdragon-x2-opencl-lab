"""Specialize the pinned lab module for the Llama 3.2 1B attention shapes."""
import sys
import subprocess
from pathlib import Path

root = Path(sys.argv[1])


def replace(name, old, new):
    p = root / name
    text = p.read_text()
    assert text.count(old) == 1, (name, old)
    p.write_text(text.replace(old, new))


replace("cl-common.h", "    ggml_opencl_rope_kernels rope = {};",
        "    ggml_cl_buffer lab_angles;\n    ggml_opencl_rope_kernels rope = {};")
replace("ops/rope.cpp", "const std::string & compile_opts = backend_ctx->kernel_compile_opts;",
        'const std::string compile_opts = "-cl-std=CL3.0";')
marker = "    size_t global_work_size[] ="
replace("ops/rope.cpp", marker, r"""
    if (kernel == backend_ctx->rope.kernel_rope_norm_f32) {
        auto & angles = backend_ctx->lab_angles;
        int use = src2 && src2->type == GGML_TYPE_F32 && src2->ne[0] == 32 && src2->nb[0] == 4 &&
            n_dims == 64 && ne00 == 64 && n_offs == 0 && freq_base == 500000.f &&
            freq_scale == 1.f && attn_factor == 1.f && ext_factor == 0.f && !getenv("LAB_OLD_ROPE");
        if (use && !angles.buffer) {
            constexpr int count = 16384;
            std::vector<float> table(count*64 + 32);
            float * factors = table.data() + count*64;
            CL_CHECK(clEnqueueReadBuffer(backend_ctx->queue, extra2->data_device, CL_TRUE, offset2,
                                        32*sizeof(float), factors, 0, nullptr, nullptr));
            const float step = powf(freq_base, -2.f/n_dims);
            for (int p = 0; p < count; ++p) {
                float theta = (float)p;
                for (int i = 0; i < 32; ++i) {
                    float angle = theta / factors[i];
                    table[p*64+2*i] = cosf(angle);
                    table[p*64+2*i+1] = sinf(angle);
                    theta *= step;
                }
            }
            angles.allocate(backend_ctx->context, table.size()*sizeof(float));
            CL_CHECK(clEnqueueWriteBuffer(backend_ctx->queue, angles.buffer, CL_TRUE, 0,
                                         table.size()*sizeof(float), table.data(), 0, nullptr, nullptr));
            GGML_LOG_INFO("lab angles initialized\n");
        }
        CL_CHECK(clSetKernelArg(kernel, 34, sizeof(cl_mem), use ? &angles.buffer : &extra0->data_device));
        CL_CHECK(clSetKernelArg(kernel, 35, sizeof(int), &use));
    }
""" + marker)
p = root / "kernels/rope.cl"
s = p.read_text().replace("int n_offs\n)", "int n_offs, global const float *angles, int use\n)", 1)
assert "int use" in s
marker = "            dst_data[0] = x0*cos_sin_theta.s0 - x1*cos_sin_theta.s1;"
assert marker in s
p.write_text("#pragma OPENCL FP_CONTRACT OFF\n" + s.replace(marker, """            if (use && (uint)pos[i2] < 16384 && angles[16384*64+ic] == src2[ic]) {
                float2 cs = vload2(pos[i2]*32+ic, angles);
                dst_data[0] = fma(-x1, cs.y, x0*cs.x);
                dst_data[1] = fma(x0, cs.y, x1*cs.x);
                continue;
            }
""" + marker, 1))

stream = "#define LAB_STREAM 1\n" if "--stream" in sys.argv else ""
p.write_text(p.read_text() + "\n" + stream + subprocess.check_output([sys.executable, "rescale.py"], text=True)
             + Path("rescale.cl").read_text() + Path("attention-neon.cl").read_text())
replace("cl-common.h", "    ggml_cl_buffer lab_angles;", """    ggml_cl_buffer lab_angles;
    cl_kernel lab_attention = nullptr;""")
replace("cl-common.h", "    ~ggml_backend_opencl_context() {", """    ~ggml_backend_opencl_context() {
        if (lab_attention) CL_CHECK(clReleaseKernel(lab_attention));""")
replace("ops/rope.cpp", "        CL_CHECK(clReleaseProgram(prog));", """        CL_CHECK((backend_ctx->lab_attention = clCreateKernel(prog, "lab_attention", &err), err));
        CL_CHECK(clReleaseProgram(prog));""")
marker = "    bool use_q1_vec = false;"
replace("ops/flash_attn.cpp", marker, r"""
    if (is_mixed && n_batch == 1 && n_head == 32 && n_head_kv == 8 && n_q >= 64 &&
        d_head_q == 64 && d_head_v == 64 && n_kv % 64 == 0 && n_kv == v->ne[1] &&
        mask && mask->type == GGML_TYPE_F16 && mask_ne2 == 1 && mask_ne3 == 1 &&
        mask->ne[0] >= n_kv && mask->ne[1] >= n_q && mask->nb[0] == 2 &&
        !sinks && !dst->src[5] && !dst->src[6] && !dst->src[7] &&
        scale == 0.125f && max_bias == 0 && logit_softcap == 0 &&
        q->nb[0] == 4 && k->nb[0] == 2 && v->nb[0] == 2 && dst->nb[0] == 4 &&
        dst->type == GGML_TYPE_F32 && !getenv("LAB_OLD_FA")) {
        cl_kernel lab = backend_ctx->lab_attention;
        int index = 0;
        auto arg = [&](const auto & x) { CL_CHECK(clSetKernelArg(lab, index++, sizeof(x), &x)); };
        arg(extra_q->data_device); arg(offset_q); arg(q_nb1); arg(q_nb2);
        arg(extra_k->data_device); arg(offset_k); arg(k_nb1); arg(k_nb2);
        arg(extra_v->data_device); arg(offset_v); arg(v_nb1); arg(v_nb2);
        arg(mask_buffer); arg(offset_mask); arg(mask_nb1);
        arg(extra_o->data_device); arg(offset_o); arg(o_nb2); arg(o_nb1);
        arg(n_kv);
        const int variant = getenv("LAB_FA_TEST") ? atoi(getenv("LAB_FA_TEST")) : 0;
        arg(variant);
        // Bound query-key work from the very first batch and
        // finish each slice so Rusticl cannot coalesce them into a long job.
        const int slice = std::max(1, 262144 / n_kv);
        CL_CHECK(clFinish(backend_ctx->queue));
        for (int first = 0; first < n_q; first += slice) {
            CL_CHECK(clSetKernelArg(lab, index, sizeof(first), &first));
            size_t global[] = {size_t(std::min(slice, n_q-first))*64, size_t(n_head)}, local[] = {64, 1};
            backend_ctx->enqueue_ndrange_kernel(lab, 2, global, local, dst);
            CL_CHECK(clFinish(backend_ctx->queue));
        }
        return;
    }
""" + marker)
