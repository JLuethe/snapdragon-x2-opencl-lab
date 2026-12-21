"""Isolated Q8_0 conversion. Keep the final device wait before returning host ownership."""
def instrument(source):
    start=source.index('    if (tensor->type == GGML_TYPE_Q8_0) {')
    end=source.index('        tensor->extra = extra;',source.index('cl_kernel kernel = backend_ctx->repack.kernel_convert_block_q8_0;',start))
    body=source[start:end]
    upload='cl_mem data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);'
    assert body.count(upload)==1 and body.count('0, NULL, &evt));')==1
    body=body.replace(upload,'''cl_event uploaded = nullptr;
        cl_mem data_device = nullptr;
        if (getenv("X2_UPLOAD_EVENT") && !offset && size == ggml_nbytes(tensor) && size <= 32*1024*1024) {
            cl_command_queue_properties props = 0;
            CL_CHECK(clGetCommandQueueInfo(queue, CL_QUEUE_PROPERTIES, sizeof(props), &props, nullptr));
            if (!(props & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE)) {
                data_device = clCreateBuffer(context, CL_MEM_READ_WRITE, size, nullptr, &err);
                CL_CHECK(err);
                CL_CHECK(clEnqueueWriteBuffer(queue, data_device, CL_FALSE, 0, size, data, 0, nullptr, &uploaded));
            }
        }
        if (!uploaded) {
            data_device = ggml_cl_create_temp_upload_buffer(context, queue, ggml_nbytes(tensor), data, tensor->name);
        }''').replace('0, NULL, &evt));','''uploaded ? 1 : 0, uploaded ? &uploaded : nullptr, &evt));
        if (uploaded) {
            CL_CHECK(clReleaseEvent(uploaded));
            fprintf(stderr,"upload_dependency %zu\\n",size);
        }''')
    return source[:start]+body+source[end:]
