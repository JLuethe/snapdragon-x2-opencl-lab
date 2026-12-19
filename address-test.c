#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OK(call) do { cl_int status = (call); if (status != CL_SUCCESS) { \
    fprintf(stderr, "%s failed (%d)\n", #call, status); return 1; } } while (0)

static int compile(cl_context ctx, cl_device_id gpu, const char *path, int original, int argsort) {
    FILE *f = fopen(path, "rb");
    if (!f) return 1;
    char data[65536] = {0};
    size_t n = fread(data, 1, sizeof(data)-1, f);
    int valid = n > 0 && feof(f);
    fclose(f);
    if (!valid) return 1;
    const char *src = data;
    cl_int err;
    cl_program program = clCreateProgramWithSource(ctx, 1, &src, &n, &err);
    OK(err);
    err = clBuildProgram(program, 1, &gpu, "-cl-std=CL3.0", NULL, NULL);
    if (err == CL_BUILD_PROGRAM_FAILURE && original) {
        char log[16384] = {0};
        OK(clGetProgramBuildInfo(program, gpu, CL_PROGRAM_BUILD_LOG, sizeof log, log, NULL));
        puts(log);
        if (argsort) {
            if (!strstr(log, "incompatible pointer types") || !strstr(log, "src0") || !strstr(log, "dst")) return 1;
        } else if (!strstr(log, "address space") || !strstr(log, "scales")) {
            return 1;
        }
    } else {
        OK(err);
        cl_kernel kernel = clCreateKernel(program, argsort ? "kernel_argsort_f32_i32" : "kernel_mul_mm_q4_k_f32_l4_lm", &err);
        OK(err);
        OK(clReleaseKernel(kernel));
        printf("%s kernel created\n", original ? "original" : "fixed");
    }
    OK(clReleaseProgram(program));
    return 0;
}

int main(int argc, char **argv) {
    int argsort = argc == 4 && strcmp(argv[3], "--argsort") == 0;
    if (argc != 3 && !argsort) return 2;
    cl_platform_id p;
    cl_device_id gpu;
    cl_int err;
    cl_bool generic;
    char name[256];
    OK(clGetPlatformIDs(1, &p, NULL));
    OK(clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &gpu, NULL));
    OK(clGetDeviceInfo(gpu, CL_DEVICE_NAME, sizeof name, name, NULL));
    OK(clGetDeviceInfo(gpu, CL_DEVICE_GENERIC_ADDRESS_SPACE_SUPPORT, sizeof generic, &generic, NULL));
    printf("%s, generic address space %u\n", name, generic);
    cl_context ctx = clCreateContext(NULL, 1, &gpu, NULL, NULL, &err);
    OK(err);
    int failed = compile(ctx, gpu, argv[1], 1, argsort) || compile(ctx, gpu, argv[2], 0, argsort);
    OK(clReleaseContext(ctx));
    return failed;
}
