#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#define OK(x)                                                                                                     \
    do {                                                                                                          \
        int rc = (x);                                                                                             \
        if (rc) {                                                                                                 \
            fprintf(stderr, "OpenCL error %d at line %d\n", rc, __LINE__);                                        \
            exit(1);                                                                                              \
        }                                                                                                         \
    } while (0)

int main(int argc, char **argv) {
    const bool blocks = argc == 4 && std::string(argv[3]) == "blocks";
    const bool large = argc == 4 && std::string(argv[3]) == "large";
    const bool pipeline = argc == 4 && std::string(argv[3]) == "pipeline";
    if (argc != 3 && !blocks && !large && !pipeline)
        return 2;
    cl_platform_id platform;
    cl_device_id device;
    OK(clGetPlatformIDs(1, &platform, nullptr));
    OK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &device, nullptr));
    int err;
    auto ctx = clCreateContext(nullptr, 1, &device, nullptr, nullptr, &err);
    OK(err);
    cl_queue_properties props[] = {CL_QUEUE_PROPERTIES, CL_QUEUE_PROFILING_ENABLE, 0};
    auto queue = clCreateCommandQueueWithProperties(ctx, device, props, &err);
    OK(err);
    const int K = 2048, M = 2048, N = 512;
    std::vector<unsigned char> q(M * K / 2);
    std::vector<unsigned short> d(M * K / 32, 0x2800); // 1/32
    std::vector<float> x(N * K), y(M * N);
    unsigned seed = 42;
    auto rnd = [&]() {
        seed = seed * 1664525 + 1013904223;
        return int(seed >> 24);
    };
    for (auto &v : q)
        v = rnd();
    for (auto &v : x)
        v = (rnd() - 128) / 128.f;
    auto upload = [&](auto &v) {
        auto m =
            clCreateBuffer(ctx, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, v.size() * sizeof(v[0]), v.data(), &err);
        OK(err);
        return m;
    };
    cl_mem a = upload(q), b = upload(d), c = upload(x), out = upload(y);
    if (pipeline) puts("unroll,store,layout,median_ms");
    else puts((blocks || large) ? "bm,bn,tm,tn,group,storage,median_ms" : "layout,tm,tn,group,storage,median_ms");
    for (int unroll : {0, 1, 2, 4, 8, 16, 32})
    for (int store : {0, 1}) {
    if (!pipeline && (store || unroll)) continue;
    for (int bm : {32, 64, 128})
    for (int bn : {32, 64, 128})
    for (int layout : {1, 2})
        for (int tm : {2, 4, 8})
            for (int tn : {2, 4, 8})
                for (bool half : {false, true}) {
                    if (pipeline && (bm != 128 || bn != 64 || tm != 4 || tn != 8 || !half || layout != 1)) continue;
                    if (!large && !pipeline && (bm == 128 || bn == 128)) continue;
                    if (large && (layout != 1 || bm < 64 || bn < 64 || tm < 4 || tn < 4 || !half)) continue;
                    if (!blocks && !large && !pipeline && (bm != 64 || bn != 64 || tm == 2 || tn == 2)) continue;
                    const size_t w = bm*bn / (tm*tn);
                    if (large && w > 256) continue;
                    if (blocks && (layout != 1 || w < 64 || w > 256 || w > size_t(bm * 4) || w > size_t(bn * 8) || tm*tn > 32)) continue;
                    std::ifstream file(argv[layout]);
                    std::string src{std::istreambuf_iterator<char>(file), {}};
                    auto replace = [&](std::string from, std::string to) {
                        for (size_t pos = 0; (pos = src.find(from, pos)) != std::string::npos; pos += to.size())
                            src.replace(pos, from.size(), to);
                    };
                    replace("#define BM 64", "#define BM " + std::to_string(bm));
                    replace("#define BN 64", "#define BN " + std::to_string(bn));
                    replace("#define TM 4", "#define TM " + std::to_string(tm));
                    replace("#define TN 8", "#define TN " + std::to_string(tn));
                    if (half)
                        replace("local float buf", "local half buf");
                    if (pipeline && unroll) {
                        replace("        for (int i = 0; i < BK;", "        #pragma unroll " + std::to_string(unroll) + "\n        for (int i = 0; i < BK;");
                    }
                    if (pipeline && store) {
                        src.resize(src.rfind("    for (int cc = 0; cc < TN; cc++)"));
                        src += R"(
    for (int cc = 0; cc < TN; cc++) {
        if (dc + cc >= ne11 || dr >= ne01) continue;
        int index = offsets + (dc + cc)*stride_d + dr;
        if (dr + TM <= ne01) {
            vstore4(vload4(cc, sums), 0, dst + index);
        } else {
            for (int r = 0; r < TM && dr+r < ne01; r++) dst[index+r] = sums[cc*TM+r];
        }
    }
}
)";
                    }
                    const char *text = src.c_str();
                    auto prog = clCreateProgramWithSource(ctx, 1, &text, nullptr, &err);
                    OK(err);
                    OK(clBuildProgram(prog, 1, &device, "-cl-std=CL3.0", nullptr, nullptr));
                    auto kernel = clCreateKernel(prog, "kernel_mul_mm_q4_0_f32_l4_lm", &err);
                    OK(err);
                    cl_uint idx = 0;
                    auto arg = [&](auto val) { OK(clSetKernelArg(kernel, idx++, sizeof(val), &val)); };
                    arg(a);
                    arg(b);
                    arg(c);
                    arg(cl_ulong(0));
                    arg(out);
                    arg(cl_ulong(0));
                    for (int val : {K, M, 1, N, 1, K, K, M, M * K, N * K, M * N, 1, 1})
                        arg(val);
                    size_t g[] = {size_t(M / bm) * w, size_t(N / bn), 1}, l[] = {w, 1, 1};
                    std::vector<double> times;
                    for (int i = 0; i < 6; i++) {
                        cl_event ev;
                        OK(clEnqueueNDRangeKernel(queue, kernel, 3, nullptr, g, l, 0, nullptr, &ev));
                        OK(clWaitForEvents(1, &ev));
                        cl_ulong start, end;
                        OK(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(start), &start,
                                                   nullptr));
                        OK(clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(end), &end, nullptr));
                        OK(clReleaseEvent(ev));
                        if (i)
                            times.push_back((end - start) / 1e6);
                    }
                    OK(clEnqueueReadBuffer(queue, out, CL_TRUE, 0, y.size() * sizeof(float), y.data(), 0, nullptr,
                                           nullptr));
                    for (int i = 0; i < 257; i++) {
                        int r = (i * 151) % M, col = (i * 199) % N;
                        float ref = 0;
                        for (int k = 0; k < K; k++) {
                            int v = q[r * K / 2 + (k / 32) * 16 + k % 16];
                            ref += (((v >> (4 * ((k / 16) % 2))) & 15) - 8) * x[col * K + k] / 32;
                        }
                        if (y[col * M + r] != ref)
                            return 3;
                    }
                    std::sort(times.begin(), times.end());
                    if (pipeline) printf("%d,%d,128x64,%.4f\n", unroll, store, times[2]);
                    else {
                        if (blocks || large) printf("%d,%d,", bm, bn);
                        else printf("%s,", layout == 1 ? "plain" : "strided");
                        printf("%d,%d,%zu,%s,%.4f\n", tm, tn, w,
                               half ? "f16" : "f32", times[2]);
                    }
                    fflush(stdout);
                    OK(clReleaseKernel(kernel));
                    OK(clReleaseProgram(prog));
                }
    }
    for (auto mem : {a, b, c, out})
        OK(clReleaseMemObject(mem));
    OK(clReleaseCommandQueue(queue));
    OK(clReleaseContext(ctx));
}
