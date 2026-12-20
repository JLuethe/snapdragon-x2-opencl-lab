#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <random>
#include <string>
#include <vector>
#define OK(call)                                                                                             \
    do {                                                                                                     \
        int rc = (call);                                                                                     \
        if (rc) {                                                                                            \
            fprintf(stderr, "OpenCL error %d line %d\n", rc, __LINE__);                                      \
            exit(1);                                                                                         \
        }                                                                                                    \
    } while (0)
struct config {
    int bm, bn, tm, tn, strip, vec;
};
int main(int argc, char **argv) {
    cl_platform_id platform;
    cl_device_id dev;
    OK(clGetPlatformIDs(1, &platform, nullptr));
    OK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &dev, nullptr));
    int err;
    auto ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    OK(err);
    cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    auto queue = clCreateCommandQueueWithProperties(ctx, dev, props, &err);
    OK(err);
    std::ifstream file(".lab/gemm/tile.cl");
    std::string source{std::istreambuf_iterator<char>(file), {}};
    auto src = source.c_str();
    const int m = 2048, n = 512, k = 2048;
    std::mt19937 rng(321);
    std::uniform_real_distribution<float> rnd(-1, 1);
    std::vector<unsigned char> q(m * k / 2);
    std::vector<__fp16> scale(m * k / 32);
    std::vector<float> input(n * k), out(m * n), ref;
    for (auto &v : q)
        v = rng() & 255;
    for (auto &v : scale)
        v = rnd(rng) / 8;
    for (auto &v : input)
        v = rnd(rng);
    auto upload = [&](auto &v) {
        auto mem = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, v.size() * sizeof(v[0]),
                                  v.data(), &err);
        OK(err);
        return mem;
    };
    auto a = upload(q), b = upload(scale), d = upload(input), e = upload(out);
    const config base{64, 64, 4, 4, 0, 0};
    std::vector<config> trials;
    if (argc == 2 && std::string(argv[1]) == "nibbles") {
        for (int r = 0; r < 3; ++r)
            for (int vec : {1,2,3,4,4,3,2,1})
                trials.push_back({32,32,2,4,0,vec});
    } else if (argc == 7) {
        config best{atoi(argv[1]), atoi(argv[2]), atoi(argv[3]), atoi(argv[4]), atoi(argv[5]), atoi(argv[6])};
        for (int i = 0; i < 3; ++i)
            trials.insert(trials.end(), {base, best, best, base});
    } else if (argc == 1) {
        for (int bm : {64, 32})
            for (int bn : {64, 32})
                for (int tm : {2, 4, 8})
                    for (int tn : {2, 4, 8}) {
                        int wg = bm * bn / (tm * tn);
                        if (wg < 64 || wg > 256)
                            continue;
                        for (int strip : {0, 1})
                            for (int vec : {0, 1})
                                trials.push_back({bm, bn, tm, tn, strip, vec});
                    }
        trials.insert(trials.begin(), base);
    } else if (argc == 2 && std::string(argv[1]) == "wide") {
        for (int bm : {64, 32, 16})
            for (int bn : {64, 32, 16})
                for (int tm : {1, 2, 4, 8})
                    for (int tn : {1, 2, 4, 8}) {
                        int wg = bm * bn / (tm * tn);
                        if (wg < 128 || wg > 1024 || tm * tn > 8 ||
                            (bm >= 32 && bn >= 32 && tm >= 2 && tn >= 2 && wg <= 256))
                            continue;
                        for (int strip : {0})
                            for (int vec : {0})
                                trials.push_back({bm, bn, tm, tn, strip, vec});
                    }
        trials.insert(trials.begin(), base);
    } else
        return 2;
    puts("bm,bn,tm,tn,strip,vec,median_ms,changed");
    cl_mem packed = clCreateBuffer(ctx, CL_MEM_READ_WRITE, n * k / 32 * 36, nullptr, &err);
    OK(err);
    for (auto [bm, bn, tm, tn, strip, vec] : trials) {
        if (bm <= 0 || bn <= 0 || tn <= 0 || tm <= 0 || m % bm || n % bn)
            return 2;
        auto prog = clCreateProgramWithSource(ctx, 1, &src, nullptr, &err);
        OK(err);
        char flags[256];
        snprintf(flags, sizeof flags, "-cl-std=CL3.0 -DBM=%d -DBN=%d -DTM=%d -DTN=%d -DSTRIP=%d -DVEC=%d", bm,
                 bn, tm, tn, strip, vec);
        if (clBuildProgram(prog, 1, &dev, flags, nullptr, nullptr)) {
            char log[4096] = {};
            clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, nullptr);
            fprintf(stderr, "%s\n", log);
            return 3;
        }
        if (ref.empty()) {
            auto pack = clCreateKernel(prog, "lab_pack", &err);
            OK(err);
            cl_ulong offset = 0;
            int blocks = k / 32;
            size_t count = n * blocks;
            OK(clSetKernelArg(pack, 0, sizeof d, &d));
            OK(clSetKernelArg(pack, 1, sizeof offset, &offset));
            OK(clSetKernelArg(pack, 2, sizeof packed, &packed));
            OK(clSetKernelArg(pack, 3, sizeof n, &n));
            OK(clSetKernelArg(pack, 4, sizeof blocks, &blocks));
            OK(clEnqueueNDRangeKernel(queue, pack, 1, nullptr, &count, nullptr, 0, nullptr, nullptr));
            OK(clReleaseKernel(pack));
        }
        auto kernel = clCreateKernel(prog, "kernel_mul_mm_q4_0_f32_l4_lm", &err);
        OK(err);
        int idx = 0;
        auto add = [&](auto arg) { OK(clSetKernelArg(kernel, idx++, sizeof(arg), &arg)); };
        add(a);
        add(b);
        add(packed);
        add(cl_ulong(0));
        add(e);
        add(cl_ulong(0));
        for (int arg : {k, m, 1, n, 1, k, k, m, m * k, n * k, n * m, 1, 1})
            add(arg);
        size_t local[] = {size_t(bm * bn / (tm * tn)), 1, 1},
               global[] = {m / bm * local[0], size_t(n / bn), 1};
        std::vector<double> times;
        for (int r = 0; r < 7; r++) {
            cl_event ev;
            OK(clEnqueueNDRangeKernel(queue, kernel, 3, nullptr, global, local, 0, nullptr, &ev));
            OK(clWaitForEvents(1, &ev));
            cl_ulong t0, t1;
            OK(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof t0, &t0, nullptr));
            OK(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof t1, &t1, nullptr));
            OK(clReleaseEvent(ev));
            if (r >= 2)
                times.push_back((t1 - t0) * 1e-6);
        }
        OK(clEnqueueReadBuffer(queue, e, CL_TRUE, 0, out.size() * 4, out.data(), 0, nullptr, nullptr));
        if (ref.empty())
            ref = out;
        int changed = 0;
        for (size_t j = 0; j < out.size(); ++j)
            changed += !std::isfinite(out[j]) || out[j] != ref[j];
        std::sort(times.begin(), times.end());
        printf("%d,%d,%d,%d,%d,%d,%.6f,%d\n", bm, bn, tm, tn, strip, vec, times[2], changed);
        fflush(stdout);
        if (changed)
            return 4;
        OK(clReleaseKernel(kernel));
        OK(clReleaseProgram(prog));
    }
    for (auto mem : {a, b, d, e, packed})
        OK(clReleaseMemObject(mem));
    OK(clReleaseCommandQueue(queue));
    OK(clReleaseContext(ctx));
}
