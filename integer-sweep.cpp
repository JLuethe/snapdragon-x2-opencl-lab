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
    int tm, tn, packed;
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
    std::ifstream file("q4-cpu.cl");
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
    const config base{4, 8, 0};
    std::vector<config> trials;
    if (argc == 4) {
        const config chosen{atoi(argv[1]), atoi(argv[2]), atoi(argv[3])};
        for (int i = 0; i < 4; ++i)
            trials.insert(trials.end(), {base, chosen, chosen, base});
    } else {
        for (config c :
             {base, config{4, 4, 0}, config{8, 4, 0}, config{8, 8, 0}, config{2, 8, 0}, config{8, 2, 0}})
            for (int packed : {0, 1})
                trials.push_back({c.tm, c.tn, packed});
    }
    puts("tm,tn,packed,threads,median_ms,changed");
    for (auto [tm, tn, packed] : trials) {
        if (tm <= 0 || tn <= 0 || tm > 64 || tn > 64 || 64 % tm || 64 % tn || tm * tn < 16 || tm * tn > 64)
            return 2;
        auto prog = clCreateProgramWithSource(ctx, 1, &src, nullptr, &err);
        OK(err);
        char flags[256];
        snprintf(flags, sizeof flags, "-cl-std=CL3.0 -DQ4_AFFINE=0 -DTM=%d -DTN=%d %s", tm, tn,
                 packed ? "-DPACKED" : "");
        if (clBuildProgram(prog, 1, &dev, flags, nullptr, nullptr)) {
            char log[4096] = {};
            clGetProgramBuildInfo(prog, dev, CL_PROGRAM_BUILD_LOG, sizeof log, log, nullptr);
            fprintf(stderr, "%s\n", log);
            return 3;
        }
        auto kernel = clCreateKernel(prog, "kernel_mul_mm_q4_0_f32_l4_lm", &err);
        OK(err);
        int idx = 0;
        auto add = [&](auto arg) { OK(clSetKernelArg(kernel, idx++, sizeof(arg), &arg)); };
        add(a);
        add(b);
        add(d);
        add(cl_ulong(0));
        add(e);
        add(cl_ulong(0));
        for (int arg : {k, m, 1, n, 1, k, k, m, m * k, n * k, n * m, 1, 1})
            add(arg);
        size_t local[] = {size_t(4096 / (tm * tn)), 1, 1}, global[] = {m / 64 * local[0], n / 64, 1};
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
        printf("%d,%d,%d,%zu,%.6f,%d\n", tm, tn, packed, local[0], times[2], changed);
        fflush(stdout);
        if (changed)
            return 4;
        OK(clReleaseKernel(kernel));
        OK(clReleaseProgram(prog));
    }
    for (auto mem : {a, b, d, e})
        OK(clReleaseMemObject(mem));
    OK(clReleaseCommandQueue(queue));
    OK(clReleaseContext(ctx));
}
