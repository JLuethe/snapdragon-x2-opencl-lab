// Lab-only private in-order queues. Keep one conservative completion record.
// A submission on any queue invalidates the record. A blocking transfer or
// explicit fence proves completion only for its queue and only if no other
// submission finished in the meantime. No OpenCL call runs under our lock.
#include <mutex>

namespace lab_idle {
struct state {
    std::mutex mutex;
    uint64_t generation = 0;
    cl_command_queue idle = nullptr;
};
inline state & tracker() {
    static state s;
    return s;
}
inline uint64_t before(cl_command_queue queue, bool *skip = nullptr) {
    auto &s = tracker();
    std::lock_guard<std::mutex> lock(s.mutex);
    if (skip) *skip = s.idle == queue;
    return s.generation;
}
inline void after(cl_command_queue queue = nullptr, uint64_t generation = 0) {
    auto &s = tracker();
    std::lock_guard<std::mutex> lock(s.mutex);
    s.idle = generation == s.generation ? queue : nullptr;
    ++s.generation;
}
template<class F>
inline auto submit(F fn) -> decltype(fn()) {
    auto result = fn();
    after();
    return result;
}
template<class F>
inline cl_int transfer(cl_command_queue queue, cl_bool blocking, F fn) {
    const auto epoch = before(queue);
    const cl_int result = fn();
    if (blocking && result == CL_SUCCESS) after(queue, epoch);
    else after();
    return result;
}
}
