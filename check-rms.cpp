#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <random>
#include <vector>
#define OK(x)                                                                                                \
    do {                                                                                                     \
        int e = (x);                                                                                         \
        if (e) {                                                                                             \
            fprintf(stderr, "CL %d at %d\n", e, __LINE__);                                                   \
            exit(2);                                                                                         \
        }                                                                                                    \
    } while (0)
int main() {
    cl_platform_id platform;
    cl_device_id dev;
    OK(clGetPlatformIDs(1, &platform, nullptr));
    OK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &dev, nullptr));
    int err;
    auto ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    OK(err);
    auto queue = clCreateCommandQueueWithProperties(ctx, dev, nullptr, &err);
    OK(err);
    std::ifstream file(".lab/q4norm-src/ggml/src/ggml-opencl/kernels/rms_norm.cl");
    std::string src{std::istreambuf_iterator<char>(file), {}};
    auto data = src.c_str();
    auto prog = clCreateProgramWithSource(ctx, 1, &data, nullptr, &err);
    OK(err);
    if (clBuildProgram(prog, 1, &dev, "-cl-std=CL3.0", nullptr, nullptr)) {
        char log[8192] = {};
        clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, nullptr);
        fprintf(stderr, "%s\n", log);
        return 2;
    }
    constexpr int n = 2048, rows = 4096;
    const cl_ulong pitch = n * 4, plane = rows * pitch;
    std::mt19937 rng(43);
    std::uniform_real_distribution<float> rnd(-1, 1);
    std::vector<float> input(n * rows), weights(n), output(n * rows);
    for (auto &w : weights)
        w = rnd(rng) * 2;
    for (int i = 1; i < rows; i++)
        for (int j = 0; j < n; j++)
            input[i * n + j] = std::ldexp(rnd(rng), i % 31 - 15 + (j == 17 && i % 3 == 0 ? 8 : 0));
    auto upload = [&](auto &v) {
        auto mem =
            clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, v.size() * 4, v.data(), &err);
        OK(err);
        return mem;
    };
    auto x = upload(input), w = upload(weights), y = upload(output);
    puts("fused,threads,eps,rows,elements,changed_rows,changed_elements,max_abs,nmse");
    bool failed = false;
    for (bool fused : {false, true})
        for (float eps : {1e-5f, 1e-6f}) {
            auto kernel = clCreateKernel(prog, fused ? "kernel_rms_norm_mul" : "kernel_rms_norm", &err);
            OK(err);
            int idx = 0;
            auto add = [&](auto arg) { OK(clSetKernelArg(kernel, idx++, sizeof(arg), &arg)); };
            add(x);
            add(cl_ulong(0));
            if (fused) {
                add(w);
                add(cl_ulong(0));
            }
            add(y);
            add(cl_ulong(0));
            add(n);
            add(rows);
            add(1);
            add(1);
            add(pitch);
            add(plane);
            add(plane);
            if (fused) {
                add(n);
                add(1);
                add(1);
                add(1);
                add(pitch);
                add(pitch);
                add(pitch);
                add(pitch);
                add(plane);
                add(plane);
            }
            add(eps);
            OK(clSetKernelArg(kernel, idx++, 64 * 4, nullptr));
            size_t local[] = {fused ? 256u : 64u, 1, 1}, global[] = {rows * local[0], 1, 1};
            OK(clEnqueueNDRangeKernel(queue, kernel, 3, nullptr, global, local, 0, nullptr, nullptr));
            OK(clEnqueueReadBuffer(queue, y, CL_TRUE, 0, output.size() * 4, output.data(), 0, nullptr,
                                   nullptr));
            double norm = 0, diff = 0, peak = 0;
            int changes = 0, changed_rows = 0;
            for (int i = 0; i < rows; i++) {
                double sum = 0;
                for (int j = 0; j < n; j++) {
                    float v = input[i * n + j];
                    sum += double(v * v);
                }
                float scale = 1.0f / std::sqrt(float(sum / n) + eps);
                int prev = changes;
                for (int j = 0; j < n; j++) {
                    float ref = input[i * n + j] * scale * (fused ? weights[j] : 1.0f);
                    double delta = double(output[i * n + j]) - ref;
                    norm += double(ref) * ref;
                    diff += delta * delta;
                    peak = std::max(peak, std::abs(delta));
                    changes += delta != 0;
                }
                changed_rows += changes != prev;
            }
            printf("%d,%zu,%.2g,%d,%d,%d,%d,%.9g,%.9g\n", fused, local[0], eps, rows, n * rows, changed_rows,
                   changes, peak, diff / norm);
            failed |= changes != 0;
            OK(clReleaseKernel(kernel));
        }
    for (auto mem : {x, w, y})
        OK(clReleaseMemObject(mem));
    OK(clReleaseProgram(prog));
    OK(clReleaseCommandQueue(queue));
    OK(clReleaseContext(ctx));
    return failed;
}
