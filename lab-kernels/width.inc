// Reject incompatible runtimes before the scheduler places any tensors.
static bool lab_width_supported(cl_device_id dev) {
    const char * src = "kernel void width(global uint * out) { out[get_global_id(0)] = get_sub_group_size(); }";
    cl_int status;
    cl_context context = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &status);
    if (status != CL_SUCCESS) return false;
    cl_program program = clCreateProgramWithSource(context, 1, &src, nullptr, &status);
    bool ok = false;
    if (program && clBuildProgram(program, 1, &dev, "-cl-std=CL3.0", nullptr, nullptr) == CL_SUCCESS) {
        cl_kernel kernel = clCreateKernel(program, "width", &status);
        if (kernel) {
            ok = true;
            for (size_t local : {64u, 128u, 256u}) {
                size_t width = 0, count = 0;
                ok = ok && clGetKernelSubGroupInfo(kernel, dev, CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE,
                    sizeof(local), &local, sizeof(width), &width, nullptr) == CL_SUCCESS &&
                    clGetKernelSubGroupInfo(kernel, dev, CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE,
                    sizeof(local), &local, sizeof(count), &count, nullptr) == CL_SUCCESS &&
                    width == 64 && count == local/64;
            }
            clReleaseKernel(kernel);
        }
    }
    if (program) clReleaseProgram(program);
    clReleaseContext(context);
    return ok && !getenv("LAB_SIMULATE_WIDTH_MISMATCH");
}
