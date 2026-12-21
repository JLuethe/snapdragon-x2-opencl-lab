// Count calls from a single lab process. Counters are sampled around prefill only.
#define CL_USE_DEPRECATED_OPENCL_1_2_APIS
#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <dlfcn.h>
#include <cstdlib>

#define NEXT(fn) static auto next = reinterpret_cast<decltype(&fn)>(dlsym(RTLD_NEXT, #fn)); if (!next) std::abort()


static std::atomic<uint64_t> counts[7]{};
// Aggregate host call residence times. Never add a queue fence for timing.
static const bool measure_sync = std::getenv("LAB_SYNC_PROFILE") != nullptr;
static std::atomic<bool> active{false};
static std::atomic<uint64_t> buffers{}, buffer_bytes{}, views{};
#include "cl-events.h"
static std::atomic<uint64_t> durations[5]{}, calls[5]{};
struct Scope {
    using Clock = std::chrono::steady_clock;
    int slot;
    Clock::time_point begin;
    explicit Scope(int i) : slot(measure_sync && active.load() ? i : -1) {
        if (slot >= 0) begin = Clock::now();
    }
    ~Scope() {
        if (slot < 0) return;
        durations[slot] += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-begin).count();
        ++calls[slot];
    }
};
extern "C" void lab_snapshot(uint64_t *out) {
    if (measure_sync) {
        if (active.exchange(false)) {
            std::fprintf(stderr,"buffers,%llu,%llu,%llu\n",
                (unsigned long long)buffers.exchange(0),(unsigned long long)buffer_bytes.exchange(0),
                (unsigned long long)views.exchange(0));
            for (int i=0;i<5;++i)
                std::fprintf(stderr,"sync,%d,%llu,%llu\n",i,
                    (unsigned long long)calls[i].exchange(0),(unsigned long long)durations[i].exchange(0));
        } else active.store(true);
    }
    sample_events();
    for (int i = 0; i < 7; ++i) out[i] = counts[i].load();
}
#define IO(fn, index, qualifier) \
extern "C" cl_int fn(cl_command_queue queue, cl_mem mem, cl_bool blocking, size_t offset, size_t size, \
                     qualifier void *ptr, cl_uint n, const cl_event *events, cl_event *out) { \
    NEXT(fn); \
    Scope timer(index/2); \
    ++counts[index]; counts[index+1] += size; \
    return next(queue, mem, blocking, offset, size, ptr, n, events, out); \
}
IO(clEnqueueReadBuffer, 0, )
IO(clEnqueueWriteBuffer, 2, const)
extern "C" cl_int clWaitForEvents(cl_uint n, const cl_event *events) {
    NEXT(clWaitForEvents);
    Scope timer(2);
    ++counts[4];
    return next(n, events);
}
extern "C" cl_int clFinish(cl_command_queue queue) {
    NEXT(clFinish);
    Scope timer(3);
    ++counts[5];
    return next(queue);
}
extern "C" cl_int clEnqueueNDRangeKernel(cl_command_queue queue, cl_kernel kernel, cl_uint dim,
        const size_t *offset, const size_t *global, const size_t *local, cl_uint n,
        const cl_event *events, cl_event *out) {
    NEXT(clEnqueueNDRangeKernel);
    Scope timer(4);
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
extern "C" cl_mem clCreateSubBuffer(cl_mem buffer, cl_mem_flags flags,
        cl_buffer_create_type type, const void *info, cl_int *err) {
    NEXT(clCreateSubBuffer);
    cl_mem m=next(buffer,flags,type,info,err);
    if(m && active.load()) ++views;
    return m;
}
