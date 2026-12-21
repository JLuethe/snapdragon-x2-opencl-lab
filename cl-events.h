// For the lab's single submission thread. Only retain events within a prefill.
#include <cstdio>
#include <vector>

struct submission {
    char name[128];
    cl_event event;
};
static thread_local std::vector<submission> pending;
static thread_local bool collecting;
static thread_local size_t allocs, allocated, created;
static const bool profile = std::getenv("LAB_EVENTS") != nullptr;

extern "C" cl_command_queue clCreateCommandQueue(cl_context ctx, cl_device_id dev,
        cl_command_queue_properties props, cl_int *err) {
    NEXT(clCreateCommandQueue);
    return next(ctx, dev, profile ? props | CL_QUEUE_PROFILING_ENABLE : props, err);
}
extern "C" cl_mem clCreateBuffer(cl_context ctx, cl_mem_flags flags, size_t bytes, void *host, cl_int *err) {
    NEXT(clCreateBuffer);
    cl_mem mem = next(ctx, flags, bytes, host, err);
    if (mem && active.load()) { ++buffers; buffer_bytes+=bytes; }
    if (collecting && mem) {
        ++allocs;
        allocated += bytes;
    }
    return mem;
}
extern "C" cl_kernel clCreateKernel(cl_program program, const char *name, cl_int *err) {
    NEXT(clCreateKernel);
    cl_kernel kernel = next(program, name, err);
    if (collecting && kernel) ++created;
    return kernel;
}
static void sample_events() {
    if (!profile) return;
    collecting = !collecting;
    if (collecting) {
        allocs = allocated = created = 0;
        return;
    }
    for (auto &s : pending) {
        cl_ulong begin, end;
        if (clGetEventProfilingInfo(s.event, CL_PROFILING_COMMAND_START, sizeof begin, &begin, nullptr) ||
            clGetEventProfilingInfo(s.event, CL_PROFILING_COMMAND_END, sizeof end, &end, nullptr) ||
            end < begin || clReleaseEvent(s.event)) std::abort();
        std::fprintf(stderr, "event,%s,%llu\n", s.name, (unsigned long long)(end-begin));
    }
    std::fprintf(stderr, "allocated,%zu,%zu,%zu\n", allocs, allocated, created);
    pending.clear();
}
