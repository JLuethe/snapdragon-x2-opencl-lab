#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#define OK(x)                                                                                                \
    do {                                                                                                     \
        int rc = (x);                                                                                        \
        if (rc) {                                                                                            \
            fprintf(stderr, "OpenCL error %d at line %d\n", rc, __LINE__);                                   \
            exit(1);                                                                                         \
        }                                                                                                    \
    } while (0)
#include <random>
extern "C" void quantize_row_q8_0(const float *, void *, int64_t);
extern "C" void quantize_row_q8_1(const float *, void *, int64_t);

int main() {
    const bool mixed = std::getenv("LAB_MIXED") != nullptr;
    const bool separate = mixed || std::getenv("LAB_AFFINE") != nullptr;
    const bool tile = separate || std::getenv("LAB_TILE") != nullptr;
    const bool prepack = tile || std::getenv("LAB_PREPACK") != nullptr;
    const bool fast = prepack || std::getenv("LAB_PACKED") != nullptr;
    cl_platform_id platform;
    cl_device_id device;
    OK(clGetPlatformIDs(1, &platform, nullptr));
    OK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr));
    int err;
    auto ctx = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
    OK(err);
    auto queue = clCreateCommandQueueWithProperties(ctx, device, nullptr, &err);
    OK(err);
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> random(-1, 1);
    puts("type,m,n,k,outputs,changed,nmse,max_abs");
    for (int affine : {0, 1}) {
        const std::string variant = mixed ? "q4mixed" : separate ? "q4exact" : tile ? "q4tile" : "q4pack";
        std::ifstream f(prepack ? ".lab/" + variant + "-src/ggml/src/ggml-opencl/kernels/mul_mm_q4_" +
                                      std::to_string(affine) + "_f32_l4_lm.cl" : "q4-cpu.cl");
        if (!f) return 2;
        std::string source{std::istreambuf_iterator<char>(f), {}};
        const char *src = source.c_str();
        auto program = clCreateProgramWithSource(ctx, 1, &src, nullptr, &err);
        OK(err);
        std::string flags = "-cl-std=CL3.0 -DQ4_AFFINE=" + std::to_string(affine);
        if (std::getenv("LAB_SWAP")) {
            if (fast) return 2;
            flags += " -DTM=8 -DTN=4";
        }
        if (fast && !prepack) flags += " -DTM=4 -DTN=4 -DPACKED";
        const bool pad = std::getenv("LAB_PAD") != nullptr;
        if (pad && prepack) return 2;
        if (pad) flags += " -DLAB_PAD";
        if (clBuildProgram(program, 1, &device, flags.c_str(), nullptr, nullptr)) {
            char log[8192] = {};
            clGetProgramBuildInfo(program, device, CL_PROGRAM_BUILD_LOG, sizeof log, log, nullptr);
            fprintf(stderr, "%s\n", log);
            return 2;
        }
        auto kernel = clCreateKernel(
            program, affine ? "kernel_mul_mm_q4_1_f32_l4_lm" : "kernel_mul_mm_q4_0_f32_l4_lm", &err);
        OK(err);
        constexpr int widths[]{32, 2048, 8192};
        const int cases = tile && !affine ? 6 : 3;
        for (int test = 0; test < cases; ++test) {
            const int k = widths[test % 3], n = test < 3 ? 65 : 1;
            const int m = 67, blocks = k / 32;
            std::vector<unsigned char> q(m * k / 2);
            std::vector<__fp16> scale(m * blocks), minimum(m * blocks);
            std::vector<float> x(n * k + 4), y(m * n + 8, 12345);
            for (auto &v : q)
                v = rng() & 255;
            for (auto &v : scale)
                v = random(rng) / 8;
            for (auto &v : minimum)
                v = random(rng);
            const int first = n == 1 ? 4 : k + 4;
            for (int i = first; i < n * k + 4; i++)
                x[i] = random(rng) * 3;
            // Start with a zero row in GEMM. Include exact rounding ties in both paths.
            x[first] = 127;
            x[first + 1] = 2.5f;
            x[first + 2] = -3.5f;
            auto upload = [&](auto &v) {
                auto mem = clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
                                          v.size() * sizeof(v[0]), v.data(), &err);
                OK(err);
                return mem;
            };
            auto a = upload(q), b = upload(scale), c = upload(minimum), d = upload(x), e = upload(y);
            int index = 0;
            auto add = [&](auto arg) { OK(clSetKernelArg(kernel, index++, sizeof(arg), &arg)); };
            add(a);
            add(b);
            if (affine)
                add(c);
            cl_mem packed = nullptr;
            if (prepack) {
                const size_t count = n * blocks;
                packed = clCreateBuffer(ctx, CL_MEM_READ_WRITE, count * 36, nullptr, &err);
                OK(err);
                auto pack = clCreateKernel(program, "lab_pack", &err);
                OK(err);
                cl_ulong offset = 16;
                OK(clSetKernelArg(pack, 0, sizeof(d), &d));
                OK(clSetKernelArg(pack, 1, sizeof(offset), &offset));
                OK(clSetKernelArg(pack, 2, sizeof(packed), &packed));
                OK(clSetKernelArg(pack, 3, sizeof(n), &n));
                OK(clSetKernelArg(pack, 4, sizeof(blocks), &blocks));
                OK(clEnqueueNDRangeKernel(queue, pack, 1, nullptr, &count, nullptr, 0, nullptr, nullptr));
                OK(clReleaseKernel(pack));
            }
            add(prepack ? packed : d);
            add(cl_ulong(prepack ? 0 : 16));
            add(e);
            add(cl_ulong(16));
            for (int arg : {k, m, 1, n, 1, k, k, m, m * k, n * k, n * m, 1, 1})
                add(arg);
            const size_t wg = tile && !affine ? 128 : fast ? 256 : 128;
            const size_t edge = tile && !affine ? 32 : 64;
            const size_t rows = n == 1 ? wg : edge;
            size_t global[] = {((m+rows-1)/rows)*wg, (n+edge-1)/edge, 1}, local[] = {wg, 1, 1};
            OK(clEnqueueNDRangeKernel(queue, kernel, 3, nullptr, global, local, 0, nullptr, nullptr));
            OK(clEnqueueReadBuffer(queue, e, CL_TRUE, 0, y.size() * 4, y.data(), 0, nullptr, nullptr));
            for (int i = 0; i < 4; i++)
                if (y[i] != 12345 || y[y.size() - 1 - i] != 12345)
                    return 3;
            int changed = 0;
            double diff = 0, norm = 0, peak = 0;
            for (int col = 0; col < n; col++) {
                struct Q8 {
                    __fp16 d;
                    signed char v[32];
                };
                struct Q81 {
                    __fp16 d, s;
                    signed char v[32];
                };
                std::vector<Q8> u(blocks);
                std::vector<Q81> v(blocks);
                quantize_row_q8_0(&x[4 + col * k], u.data(), k);
                quantize_row_q8_1(&x[4 + col * k], v.data(), k);
                for (int row = 0; row < m; row++) {
                    float acc = 0, bias = 0;
                    for (int j = 0; j < blocks; j++) {
                        int ib = row * blocks + j, dot = 0;
                        for (int r = 0; r < 32; r++) {
                            int w = (q[16 * ib + r % 16] >> (r < 16 ? 0 : 4)) & 15;
                            dot += (w - (affine ? 0 : 8)) * (affine ? v[j].v[r] : u[j].v[r]);
                        }
                        float d = float(scale[ib]) * float(affine ? v[j].d : u[j].d);
                        if (affine && separate) {
                            // Match the two-row ARM Q4_1 implementation, including product rounding.
                            volatile float product = float(dot) * d;
                            acc += product;
                        } else {
                            acc = std::fma(float(dot), d, acc);
                        }
                        if (affine)
                            bias += float(minimum[ib]) * float(v[j].s);
                    }
                    double ref = acc + bias, delta = y[4 + col * m + row] - ref;
                    changed += delta != 0;
                    peak = std::max(peak, std::abs(delta));
                    diff += delta * delta;
                    norm += ref * ref;
                }
            }
            printf("q4_%d,%d,%d,%d,%d,%d,%.9g,%.9g\n", affine, m, n, k, n * m, changed, diff / norm, peak);
            if (changed || !(diff / norm < 1e-9))
                return 4;
            if (std::getenv("LAB_TIME") && k == 2048 && !prepack) {
                using Clock = std::chrono::steady_clock;
                for (int r = 0; r < 9; ++r) {
                    auto start = Clock::now();
                    for (int i = 0; i < 8; ++i)
                        OK(clEnqueueNDRangeKernel(queue, kernel, 3, nullptr, global, local, 0, nullptr, nullptr));
                    OK(clFinish(queue));
                    double us = std::chrono::duration<double, std::micro>(Clock::now()-start).count();
                    fprintf(stderr, "timing,q4_%d,%d,%d,%.3f\n", affine, pad, r, us / 8);
                }
            }
            if (packed) OK(clReleaseMemObject(packed));
            for (auto mem : {a, b, c, d, e})
                OK(clReleaseMemObject(mem));
        }
        OK(clReleaseKernel(kernel));
        OK(clReleaseProgram(program));
    }
    OK(clReleaseCommandQueue(queue));
    OK(clReleaseContext(ctx));
}
