    if (backend_ctx->portable_adreno && (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K ||
        src0->type == GGML_TYPE_Q6_K || src0->type == GGML_TYPE_IQ4_XS || src0->type == GGML_TYPE_Q5_0)) {
        cl_kernel kernel = backend_ctx->mul_mat_id.lab_routed;
        cl_mem q, high, scales, d, mins;
        int format;
        if (src0->type == GGML_TYPE_Q4_K) {
            auto p = extra0_q4_K;
            format = 4; q = high = p->q; scales = p->s; d = p->d; mins = p->dm;
        } else if (src0->type == GGML_TYPE_Q5_K) {
            auto p = extra0_q5_K;
            format = 5; q = p->q; high = p->qh; scales = p->s; d = p->d; mins = p->dm;
        } else if (src0->type == GGML_TYPE_Q6_K) {
            auto p = extra0_q6_K;
            format = 6; q = p->ql; high = p->qh; scales = p->s; d = mins = p->d;
        } else if (src0->type == GGML_TYPE_Q5_0) {
            auto p = extra0_q5_0;
            format = 50; q = scales = p->qs; high = p->qh; d = mins = p->d;
        } else {
            auto p = (ggml_tensor_extra_cl_iq4_xs *) soa0_src->extra;
            format = 8; q = p->qs; high = p->sh; scales = p->sl; d = mins = p->d;
        }
        cl_uint arg = 0;
        for (cl_mem buf : {q, high, scales, d, mins, extra1->data_device, extra2->data_device, extrad->data_device}) {
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(buf), &buf));
        }
        for (cl_ulong stride : {offset1, offset2, offsetd, nb11, nb12, nb21, (cl_ulong)dst->nb[1], (cl_ulong)dst->nb[2]}) {
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(stride), &stride));
        }
        for (int dim : {ne00, ne01, ne11, ne02, format}) {
            CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(dim), &dim));
        }
        size_t global[] = {64*(size_t)ne01, (size_t)ne20, (size_t)ne21};
        size_t local[] = {64, 1, 1};
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global, local, dst);
        return;
    }
