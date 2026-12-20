// Count calls from a single lab process. Counters are sampled around prefill only.
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <atomic>
#include <cstdint>
#include <dlfcn.h>
#include <cstdlib>

#define NEXT(fn) static auto next = reinterpret_cast<decltype(&fn)>(dlsym(RTLD_NEXT, #fn)); if (!next) std::abort()
#include "cl-events.h"

static std::atomic<uint64_t> counts[7]{};
extern "C" void lab_snapshot(uint64_t *out) {
    sample_events();
    for (int i = 0; i < 7; ++i) out[i] = counts[i].load();
}
#define IO(fn, index, qualifier) \
extern "C" cl_int fn(cl_command_queue queue, cl_mem mem, cl_bool blocking, size_t offset, size_t size, \
                     qualifier void *ptr, cl_uint n, const cl_event *events, cl_event *out) { \
    NEXT(fn); \
    ++counts[index]; counts[index+1] += size; \
    return next(queue, mem, blocking, offset, size, ptr, n, events, out); \
}
IO(clEnqueueReadBuffer, 0, )
IO(clEnqueueWriteBuffer, 2, const)
extern "C" cl_int clWaitForEvents(cl_uint n, const cl_event *events) {
    NEXT(clWaitForEvents);
    ++counts[4];
    return next(n, events);
}
extern "C" cl_int clFinish(cl_command_queue queue) {
    NEXT(clFinish);
    ++counts[5];
    return next(queue);
}
extern "C" cl_int clEnqueueNDRangeKernel(cl_command_queue queue, cl_kernel kernel, cl_uint dim,
        const size_t *offset, const size_t *global, const size_t *local, cl_uint n,
        const cl_event *events, cl_event *out) {
    NEXT(clEnqueueNDRangeKernel);
    ++counts[6];
    if (!collecting) return next(queue, kernel, dim, offset, global, local, n, events, out);
    submission s{};
    cl_int rc = next(queue, kernel, dim, offset, global, local, n, events, &s.event);
    if (rc) return rc;
    if (out) {
        if (clRetainEvent(s.event)) std::abort();
        *out = s.event;
    }
    if (clGetKernelInfo(kernel, CL_KERNEL_FUNCTION_NAME, sizeof s.name, s.name, nullptr)) std::abort();
    pending.push_back(s);
    return CL_SUCCESS;
}
