#include <cstdlib>
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <random>
#include <vector>
#define OK(x)                                                                                                \
    do {                                                                                                     \
        int status = (x);                                                                                    \
        if (status) {                                                                                        \
            fprintf(stderr, "OpenCL error %d at line %d\n", status, __LINE__);                               \
            return 1;                                                                                        \
        }                                                                                                    \
    } while (0)
int main(int argc, char **argv) {
    if (argc != 2)
        return 2;
    std::ifstream file(argv[1]);
    std::string source{std::istreambuf_iterator<char>(file), {}};
    if (source.empty())
        return 2;
    cl_platform_id platform;
    cl_device_id dev;
    OK(clGetPlatformIDs(1, &platform, nullptr));
    OK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &dev, nullptr));
    int err;
    auto ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    OK(err);
    auto queue = clCreateCommandQueue(ctx, dev, CL_QUEUE_PROFILING_ENABLE, &err);
    OK(err);
    constexpr int D = 64, N = 512, K = 8192, H = 8, G = 2;
    std::vector<float> q(N * D * H), out(N * D * H), baseline;
    std::vector<__fp16> k(K * D * G), v(K * D * G);
    std::mt19937 seed(42);
    std::uniform_real_distribution<float> rnd(-1, 1);
    for (auto &x : q)
        x = rnd(seed);
    for (auto &x : k)
        x = rnd(seed);
    for (auto &x : v)
        x = rnd(seed);
    auto upload = [&](auto &x) {
        auto mem = clCreateBuffer(ctx, CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR, x.size() * sizeof(x[0]),
                                  x.data(), &err);
        if (err)
            std::abort();
        return mem;
    };
    auto a = upload(q), b = upload(k), c = upload(v);
    auto d = clCreateBuffer(ctx, CL_MEM_WRITE_ONLY, out.size() * 4, nullptr, &err);
    OK(err);
    std::vector<double> ref;
    for (int r = 0; r < 16; r++) {
        int i = r * 33, h = r % H, kv = h / (H / G);
        double sums[D] = {}, den = 0;
        for (int j = 0; j <= K - N + i; j++) {
            double score = 0;
            for (int x = 0; x < D; x++)
                score += double(q[(h * N + i) * D + x]) * k[(kv * K + j) * D + x];
            double p = std::exp(score / 8);
            den += p;
            for (int x = 0; x < D; x++)
                sums[x] += p * v[(kv * K + j) * D + x];
        }
        for (auto x : sums)
            ref.push_back(x / den);
    }
    puts("bm,bn,split,transpose,median_ms,max_cpu_error,max_baseline_diff");
    const bool paired = std::getenv("LAB_PAIRED") != nullptr;
    for (int round = 0; round < (paired ? 8 : 1); ++round)
        for (int bm : {64, 128, 32})
            for (int bn : {32, 16, 64})
                for (int split : {2, 4, 1})
                    for (int tr : {1, 0}) {
                        if (paired && (bm != 64 || bn != 32 || split != 2))
                            continue;
                        if (round % 2)
                            tr = 1 - tr;
                        if (bm * split > 256 || bm * split < 64)
                            continue;
                        char opts[512];
                        snprintf(opts, sizeof(opts),
                                 "-cl-std=CL3.0 -cl-finite-math-only -DDK=64 -DDV=64 -DBLOCK_M=%d "
                                 "-DBLOCK_N=%d -DN_SPLIT=%d -Dcl_khr_subgroup_shuffle=1 %s",
                                 bm, bn, split, tr ? "-DFA_K_LDS_T" : "");
                        auto src = source.c_str();
                        auto program = clCreateProgramWithSource(ctx, 1, &src, nullptr, &err);
                        OK(err);
                        err = clBuildProgram(program, 1, &dev, opts, nullptr, nullptr);
                        if (err) {
                            char log[8192] = {};
                            clGetProgramBuildInfo(program, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log,
                                                  nullptr);
                            fprintf(stderr, "%s\n", log);
                            return 1;
                        }
                        auto kernel = clCreateKernel(program, "flash_attn_f32_f16", &err);
                        OK(err);
                        int arg = 0;
                        auto add = [&](auto val) {
                            if (clSetKernelArg(kernel, arg++, sizeof val, &val))
                                std::abort();
                        };
                        const cl_ulong zero = 0;
                        const cl_mem null = nullptr;
                        for (auto mem : {a, b, c, d}) {
                            add(mem);
                            add(zero);
                        }
                        add(0.125f);
                        add(N);
                        add(K);
                        add(1);
                        add(H);
                        for (auto stride : {D * 4, N * D * 4, H * N * D * 4, D * 2, K * D * 2, G * K * D * 2,
                                            D * 2, K * D * 2, G * K * D * 2, D * 4, H * D * 4, N * H * D * 4})
                            add(cl_ulong(stride));
                        add(0.f);
                        add(0.f);
                        add(0.f);
                        add(H);
                        add(0.f);
                        add(G);
                        add(null);
                        add(zero);
                        add(zero);
                        add(zero);
                        add(zero);
                        add(1);
                        add(1);
                        add(null);
                        add(zero);
                        add(null);
                        add(null);
                        add(null);
                        add(null);
                        add(0);
                        add(zero);
                        add(zero);
                        add(zero);
                        size_t local[] = {size_t(bm * split), 1}, global[] = {size_t(N * split), H};
                        std::vector<double> times;
                        for (int trial = 0; trial < 7; trial++) {
                            cl_event ev;
                            OK(clEnqueueNDRangeKernel(queue, kernel, 2, nullptr, global, local, 0, nullptr,
                                                      &ev));
                            OK(clWaitForEvents(1, &ev));
                            cl_ulong start, end;
                            OK(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof start, &start,
                                                       nullptr));
                            OK(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof end, &end,
                                                       nullptr));
                            OK(clReleaseEvent(ev));
                            if (trial >= 2)
                                times.push_back((end - start) * 1e-6);
                        }
                        OK(clEnqueueReadBuffer(queue, d, CL_TRUE, 0, out.size() * 4, out.data(), 0, nullptr,
                                               nullptr));
                        if (baseline.empty())
                            baseline = out;
                        double peak = 0, diff = 0;
                        for (size_t j = 0; j < out.size(); j++) {
                            if (!std::isfinite(out[j]))
                                return 3;
                            diff = std::max(diff, std::abs(double(out[j]) - baseline[j]));
                        }
                        for (int r = 0; r < 16; r++)
                            for (int x = 0; x < D; x++)
                                peak = std::max(peak,
                                                std::abs(ref[r * D + x] - out[(r * 33 * H + r % H) * D + x]));
                        if (peak > 1e-5 || (paired && diff != 0)) return 4;
                        std::sort(times.begin(), times.end());
                        printf("%d,%d,%d,%d,%.6f,%.9g,%.9g\n", bm, bn, split, tr, times[2], peak, diff);
                        fflush(stdout);
                        OK(clReleaseKernel(kernel));
                        OK(clReleaseProgram(program));
                    }
    for (auto mem : {a, b, c, d})
        OK(clReleaseMemObject(mem));
    OK(clReleaseCommandQueue(queue));
    OK(clReleaseContext(ctx));
}
