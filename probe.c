#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <string.h>

#define CHECK(expr) do { cl_int rc = (expr); if (rc) { \
    fprintf(stderr, "%s failed (%d)\n", #expr, rc); return 1; } } while (0)

// Exercise a single upstream kernel with four output rows per 64-lane group.
static int q4(cl_context ctx, cl_device_id gpu, cl_command_queue q) {
    FILE *f = fopen(".lab/llama/ggml/src/ggml-opencl/kernels/mul_mv_q4_0_f32.cl", "r");
    if (!f) { perror("kernel source"); return 1; }
    char source[32768] = {0};
    size_t size = fread(source, 1, sizeof source - 1, f);
    if (!feof(f) || !size) return 1;
    fclose(f);
    const char *src[] = {"#define ADRENO_GPU 1\n#define REQD_SUBGROUP_SIZE_64\n", source};
    cl_int err;
    cl_program p = clCreateProgramWithSource(ctx, 2, src, NULL, &err);
    CHECK(err);
    err = clBuildProgram(p, 1, &gpu, "-cl-std=CL3.0", NULL, NULL);
    if (err) {
        char log[16384] = {0};
        clGetProgramBuildInfo(p, gpu, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        fprintf(stderr, "%s\n", log);
        CHECK(err);
    }
    cl_kernel k = clCreateKernel(p, "kernel_mul_mat_q4_0_f32", &err);
    CHECK(err);
    size_t local = 64;
    for (size_t n = local; n <= 256; n *= 2) {
        size_t groups = 0, width = 0;
        CHECK(clGetKernelSubGroupInfo(k, gpu, CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE,
                                     sizeof n, &n, sizeof groups, &groups, NULL));
        CHECK(clGetKernelSubGroupInfo(k, gpu, CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE,
                                     sizeof n, &n, sizeof width, &width, NULL));
        printf("Q4_0 local=%zu max_subgroup=%zu subgroups=%zu\n", n, width, groups);
        if (width != 64 || groups != n / 64) return 1;
    }

    enum { rows = 2048, cols = 2048 };
    static unsigned char weights[rows][cols/32][18];
    float x[cols], out[rows] = {0}, ref[rows] = {0};
    unsigned seed = 17;
    for (int i=0; i<cols; ++i) x[i] = i%13 - 6;
    for (int r=0; r<rows; ++r) {
        for (int b=0; b<cols/32; ++b) {
            unsigned char *block = weights[r][b];
            block[1] = b%2 ? 0x38 : 0x3c; // little-endian FP16 0.5 or 1
            for (int j=0; j<16; ++j) {
                seed = seed*1664525u + 1013904223u;
                int v = block[2+j] = seed >> 24;
                ref[r] += (b%2 ? 0.5f : 1.f) *
                    (((v&15)-8)*x[32*b+j] + ((v>>4)-8)*x[32*b+j+16]);
            }
        }
    }
    void *data[] = {weights, x, out};
    size_t bytes[] = {sizeof weights, sizeof x, sizeof out};
    cl_mem buf[3];
    cl_ulong zero = 0;
    for (int i=0; i<3; ++i) {
        buf[i] = clCreateBuffer(ctx, CL_MEM_COPY_HOST_PTR, bytes[i], data[i], &err);
        CHECK(err);
        CHECK(clSetKernelArg(k, 2*i, sizeof buf[i], &buf[i]));
        CHECK(clSetKernelArg(k, 2*i+1, sizeof zero, &zero));
    }
    int dims[] = {cols, rows, 1, cols, 1, rows, 1, 1, 1};
    for (int i=0; i<9; ++i) CHECK(clSetKernelArg(k, 6+i, sizeof(int), &dims[i]));
    size_t global = rows/4*local;
    CHECK(clEnqueueNDRangeKernel(q, k, 1, NULL, &global, &local, 0, NULL, NULL));
    CHECK(clEnqueueReadBuffer(q, buf[2], CL_TRUE, 0, sizeof out, out, 0, NULL, NULL));
    for (int i=0; i<rows; ++i) {
        if (out[i] != ref[i]) {
            fprintf(stderr, "row %d expected %f got %f\n", i, ref[i], out[i]);
            return 1;
        }
    }
    printf("PASS Q4_0 x F32 %d x %d, all rows exact\n", rows, cols);
    for (int i=0; i<3; ++i) clReleaseMemObject(buf[i]);
    clReleaseKernel(k);
    clReleaseProgram(p);
    return 0;
}

int main(void) {
    cl_platform_id platform;
    cl_device_id gpu;
    char name[256];
    CHECK(clGetPlatformIDs(1, &platform, NULL));
    CHECK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &gpu, NULL));
    CHECK(clGetDeviceInfo(gpu, CL_DEVICE_NAME, sizeof name, name, NULL));
    puts(name);
    if (!strstr(name, "X2-90")) return 2;
    cl_int err;
    cl_context ctx = clCreateContext(NULL, 1, &gpu, NULL, NULL, &err);
    CHECK(err);
    cl_command_queue q = clCreateCommandQueueWithProperties(ctx, gpu, NULL, &err);
    CHECK(err);
    const char *src =
        "#pragma OPENCL EXTENSION cl_khr_fp16 : enable\n"
        "kernel void test(global uint2 *out) {"
        " uint i=get_global_id(0); half v=convert_half(i%31);"
        " uint n=get_sub_group_size();"
        " out[i]=(uint2)(convert_uint(v*v)+sub_group_reduce_add(1u), n); }";
    cl_program p = clCreateProgramWithSource(ctx, 1, &src, NULL, &err);
    CHECK(err);
    err = clBuildProgram(p, 1, &gpu, "-cl-std=CL3.0", NULL, NULL);
    if (err) {
        char log[16384] = {0};
        clGetProgramBuildInfo(p, gpu, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL);
        fprintf(stderr, "%s\n", log);
        CHECK(err);
    }
    cl_kernel k = clCreateKernel(p, "test", &err);
    CHECK(err);
    size_t count = 4096, group = 128;
    cl_uint out[4096][2] = {0};
    cl_mem buf = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, sizeof out, NULL, &err);
    CHECK(err);
    CHECK(clSetKernelArg(k, 0, sizeof buf, &buf));
    CHECK(clEnqueueNDRangeKernel(q, k, 1, NULL, &count, &group, 0, NULL, NULL));
    CHECK(clEnqueueReadBuffer(q, buf, CL_TRUE, 0, sizeof out, out, 0, NULL, NULL));
    for (unsigned i=0; i<count; ++i) {
        unsigned n=out[i][1];
        if (!n || n>group || out[i][0] != (i%31)*(i%31)+n) {
            fprintf(stderr, "Mismatch at %u, got %u subgroup %u\n", i, out[i][0], n);
            return 3;
        }
    }
    printf("PASS %zu FP16 squares + subgroup reductions, first subgroup %u\n", count, out[0][1]);
    clReleaseMemObject(buf);
    clReleaseKernel(k);
    clReleaseProgram(p);
    if (q4(ctx, gpu, q)) return 1;
    clReleaseCommandQueue(q);
    clReleaseContext(ctx);
}
