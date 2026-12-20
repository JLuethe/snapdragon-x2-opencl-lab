#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <CL/cl_ext.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#define OK(x)                                                                                                \
    do {                                                                                                     \
        cl_int error = (x);                                                                                  \
        if (error) {                                                                                         \
            std::fprintf(stderr, "CL %d line %d\n", error, __LINE__);                                        \
            return 2;                                                                                        \
        }                                                                                                    \
    } while (0)
int main(int argc, char **argv) {
    cl_platform_id platform;
    cl_device_id dev;
    OK(clGetPlatformIDs(1, &platform, nullptr));
    OK(clGetDeviceIDs(platform, CL_DEVICE_TYPE_GPU, 1, &dev, nullptr));
    char extensions[32768]{}, name[512]{};
    OK(clGetDeviceInfo(dev, CL_DEVICE_NAME, sizeof name, name, nullptr));
    OK(clGetDeviceInfo(dev, CL_DEVICE_EXTENSIONS, sizeof extensions, extensions, nullptr));
    std::printf("device,%s\n", name);
    for (const char *ext : {"cl_khr_integer_dot_product", "cl_qcom_kernel_cooperative_matrix"}) {
        std::printf("%s,%d\n", ext, std::strstr(extensions, ext) != nullptr);
    }
    cl_device_integer_dot_product_capabilities_khr caps;
    OK(clGetDeviceInfo(dev, CL_DEVICE_INTEGER_DOT_PRODUCT_CAPABILITIES_KHR, sizeof caps, &caps, nullptr));
    std::printf("capabilities,%llu\n", (unsigned long long)caps);
    for (auto key : {CL_DEVICE_INTEGER_DOT_PRODUCT_ACCELERATION_PROPERTIES_8BIT_KHR,
                     CL_DEVICE_INTEGER_DOT_PRODUCT_ACCELERATION_PROPERTIES_4x8BIT_PACKED_KHR}) {
        cl_device_integer_dot_product_acceleration_properties_khr p{};
        OK(clGetDeviceInfo(dev, key, sizeof p, &p, nullptr));
        std::printf("%s_signed_unsigned_mixed,%u,%u,%u\n",
                    key == CL_DEVICE_INTEGER_DOT_PRODUCT_ACCELERATION_PROPERTIES_8BIT_KHR ? "vector"
                                                                                          : "packed",
                    p.signed_accelerated, p.unsigned_accelerated, p.mixed_signedness_accelerated);
    }
    int err;
    auto ctx = clCreateContext(nullptr, 1, &dev, nullptr, nullptr, &err);
    OK(err);
    auto queue = clCreateCommandQueueWithProperties(ctx, dev, nullptr, &err);
    OK(err);
    if (argc != 2 ||
        (std::strcmp(argv[1], "packed") && std::strcmp(argv[1], "vector") && std::strcmp(argv[1], "mixed")))
        return 2;
    const bool packed = std::strcmp(argv[1], "packed") == 0;
    const bool mixed = std::strcmp(argv[1], "mixed") == 0;
    const char *source = mixed    ? R"(
    kernel void signed_dots(global const char4 *a, global const char4 *b, global int *out) {
        int i=get_global_id(0);
        out[i]=dot_4x8packed_us_int(as_uint(a[i]),as_uint(b[i]));
    })"
                         : packed ? R"(
    kernel void signed_dots(global const char4 *a, global const char4 *b, global int *out) {
        int i=get_global_id(0);
        out[i]=dot_4x8packed_ss_int(as_uint(a[i]),as_uint(b[i]));
    })"
                                  : R"(
    kernel void signed_dots(global const char4 *a, global const char4 *b, global int *out) {
        int i=get_global_id(0);
        out[i]=dot(a[i],b[i]);
    })";
    auto prog = clCreateProgramWithSource(ctx, 1, &source, nullptr, &err);
    OK(err);
    OK(clBuildProgram(prog, 1, &dev, "-cl-std=CL3.0", nullptr, nullptr));
    auto kernel = clCreateKernel(prog, "signed_dots", &err);
    OK(err);
    constexpr size_t n = 65536;
    std::vector<int8_t> a(n * 4), b(n * 4);
    std::vector<int> result(n);
    std::mt19937 rng(84);
    for (auto &v : a)
        v = int(rng() % 256) - 128;
    for (auto &v : b)
        v = int(rng() % 256) - 128;
    cl_mem mem[3]{};
    for (int i = 0; i < 3; i++) {
        mem[i] =
            clCreateBuffer(ctx, i < 2 ? CL_MEM_READ_ONLY | CL_MEM_COPY_HOST_PTR : CL_MEM_WRITE_ONLY, n * 4,
                           i == 2   ? nullptr
                           : i == 0 ? a.data()
                                    : b.data(),
                           &err);
        OK(err);
        OK(clSetKernelArg(kernel, i, sizeof(cl_mem), &mem[i]));
    }
    OK(clEnqueueNDRangeKernel(queue, kernel, 1, nullptr, &n, nullptr, 0, nullptr, nullptr));
    OK(clEnqueueReadBuffer(queue, mem[2], CL_TRUE, 0, n * 4, result.data(), 0, nullptr, nullptr));
    int bad = 0;
    for (size_t i = 0; i < n; i++) {
        int ref = 0;
        for (int k = 0; k < 4; k++)
            ref += (mixed ? int(uint8_t(a[i * 4 + k])) : int(a[i * 4 + k])) * b[i * 4 + k];
        bad += ref != result[i];
    }
    std::printf("test,%s,%zu,%d\n", argv[1], n, bad);
    for (auto m : mem)
        OK(clReleaseMemObject(m));
    OK(clReleaseKernel(kernel));
    OK(clReleaseProgram(prog));
    OK(clReleaseCommandQueue(queue));
    OK(clReleaseContext(ctx));
    return bad != 0;
}
