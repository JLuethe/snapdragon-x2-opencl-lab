// Sustained logical bandwidth, including OpenCL event timing and output validation.
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <omp.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define OK(expr)                                                                                             \
    do {                                                                                                     \
        cl_int status = (expr);                                                                              \
        if (status != CL_SUCCESS) {                                                                          \
            fprintf(stderr, "line %d: %d\n", __LINE__, status);                                              \
            exit(1);                                                                                         \
        }                                                                                                    \
    } while (0)
static const char *source = "kernel void stream(global const uint4 *x, global uint4 *y, uint count) {"
                            " size_t i=get_global_id(0); uint4 v=0;"
                            " for (size_t j=i; j<count; j+=get_global_size(0)) v+=x[j];"
                            " y[i]=v; }"
                            "kernel void copy_buf(global const uint4 *x, global uint4 *y) {"
                            " size_t i=get_global_id(0); y[i]=x[i]; }";
int main(void) {
    const size_t bytes = 128ul << 20, words = bytes / 4;
    uint32_t *x = malloc(bytes), *y = malloc(bytes);
    if (!x || !y)
        return 1;
    uint32_t expected = 0;
    for (size_t i = 0; i < words; i++) {
        x[i] = (uint32_t)i * 2654435761u;
        expected += x[i];
    }
    cl_platform_id p;
    cl_device_id dev;
    cl_int err;
    OK(clGetPlatformIDs(1, &p, NULL));
    OK(clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 1, &dev, NULL));
    char name[256];
    OK(clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof name, name, NULL));
    fprintf(stderr, "%s, %d CPU threads\n", name, omp_get_max_threads());
    if (!strstr(name, "X2-90"))
        return 1;
    cl_context ctx = clCreateContext(NULL, 1, &dev, NULL, NULL, &err);
    OK(err);
    cl_command_queue queue = clCreateCommandQueue(ctx, dev, CL_QUEUE_PROFILING_ENABLE, &err);
    OK(err);
    cl_program prog = clCreateProgramWithSource(ctx, 1, &source, NULL, &err);
    OK(err);
    OK(clBuildProgram(prog, 1, &dev, "", NULL, NULL));
    cl_mem a = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, bytes, x, &err);
    OK(err);
    cl_mem b = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, bytes, NULL, &err);
    OK(err);
    puts("backend,operation,trial,logical_bytes,seconds,GB_s");
    for (int copy = 0; copy < 2; copy++) {
        size_t global = copy ? bytes / 16 : 65536, local = 128;
        cl_uint count = bytes / 16;
        cl_kernel k = clCreateKernel(prog, copy ? "copy_buf" : "stream", &err);
        OK(err);
        OK(clSetKernelArg(k, 0, sizeof a, &a));
        OK(clSetKernelArg(k, 1, sizeof b, &b));
        if (!copy)
            OK(clSetKernelArg(k, 2, sizeof count, &count));
        size_t traffic = bytes * (1 + copy);
        for (int trial = -3; trial < 15; trial++) {
            cl_event ev;
            OK(clEnqueueNDRangeKernel(queue, k, 1, NULL, &global, &local, 0, NULL, &ev));
            OK(clWaitForEvents(1, &ev));
            cl_ulong start, end;
            OK(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof start, &start, NULL));
            OK(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof end, &end, NULL));
            OK(clReleaseEvent(ev));
            if (end <= start)
                return 1;
            if (trial >= 0)
                printf("OpenCL,%s,%d,%zu,%.9f,%.3f\n", copy ? "copy" : "read", trial, traffic,
                       (end - start) * 1e-9, (double)traffic / (end - start));
        }
        OK(clEnqueueReadBuffer(queue, b, CL_TRUE, 0, global * 16, y, 0, NULL, NULL));
        for (size_t i = 0; i < global * 4; i++) {
            uint32_t sum = 0;
            for (size_t j = i; j < words; j += global * 4)
                sum += x[j];
            if (y[i] != sum)
                return 2;
        }
        OK(clReleaseKernel(k));
        for (int trial = -3; trial < 15; trial++) {
            double start = omp_get_wtime();
            uint32_t sum = 0;
            if (copy) {
#pragma omp parallel for simd schedule(static)
                for (size_t i = 0; i < words; i++)
                    y[i] = x[i];
            } else {
#pragma omp parallel for simd reduction(+ : sum) schedule(static)
                for (size_t i = 0; i < words; i++)
                    sum += x[i];
            }
            double dt = omp_get_wtime() - start;
            if (!copy && sum != expected)
                return 3;
            if (trial >= 0)
                printf("CPU,%s,%d,%zu,%.9f,%.3f\n", copy ? "copy" : "read", trial, traffic, dt,
                       traffic * 1e-9 / dt);
        }
        if (copy && memcmp(x, y, bytes))
            return 4;
    }
    OK(clReleaseMemObject(a));
    OK(clReleaseMemObject(b));
    OK(clReleaseProgram(prog));
    OK(clReleaseCommandQueue(queue));
    OK(clReleaseContext(ctx));
    free(x);
    free(y);
}
