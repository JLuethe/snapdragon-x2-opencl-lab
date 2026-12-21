#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>
extern "C" void lab_snapshot(uint64_t *) __attribute__((weak));

using clock_type = std::chrono::steady_clock;
static double elapsed(clock_type::time_point start) {
    return std::chrono::duration<double, std::milli>(clock_type::now()-start).count();
}
static void check(bool ok) {
    if (!ok) throw std::runtime_error("llama.cpp operation failed");
}
#include "op-trace.h"
struct run {
    llama_model *model;
    llama_context *ctx;
    llama_batch_ext *batch;
    int vocab;
    const char * label;
    run(const char *path, ggml_backend_dev_t dev) {
        label = dev ? "device" : "CPU";
        ggml_backend_dev_t devices[] = {dev, nullptr};
        auto m = llama_model_default_params();
        m.devices = devices;
        m.n_gpu_layers = dev ? 99 : 0;
        const char *layers = std::getenv("LAB_TRACE_LAYERS");
        if (dev && layers && std::getenv("LAB_TRACE_HANDOFF")) {
            m.n_gpu_layers = std::stoi(layers);
            check(m.n_gpu_layers > 0 && m.n_gpu_layers <= 17);
        }
        model = llama_model_load_from_file(path, m);
        check(model);
        auto c = llama_context_default_params();
        c.n_ctx = std::getenv("LAB_LONG") ? 33792 : 4096;
        if (std::getenv("LAB_EXTENDED") || std::getenv("LAB_API8K")) c.n_ctx = 8448;
        c.n_batch = 2048;
        if (std::getenv("LAB_FULL_BATCH")) c.n_ubatch = 2048;
        c.n_threads = std::getenv("LAB_SIX_THREADS") ? 6 : 12;
        c.n_threads_batch = std::getenv("LAB_ALL_CORES") ? 18 : c.n_threads;
        if (std::getenv("LAB_SHORT_CONTROL")) {
            c.n_ctx = c.n_batch = c.n_ubatch = 256;
            c.n_threads = c.n_threads_batch = 2;
        }
        c.offload_kqv = c.op_offload = dev != nullptr;
        if (std::getenv("LAB_CPU_NORM_ATTN")) c.offload_kqv = false;
        if (dev && layers && std::getenv("LAB_TRACE_HANDOFF") && std::getenv("LAB_STATIC_SPLIT")) {
            c.op_offload = false;
        }
        c.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        if (std::getenv("LAB_OP_TRACE")) {
            c.cb_eval = observe;
            c.cb_eval_user_data = dev ? this : nullptr;
        }
        ctx = llama_init_from_model(model, c);
        check(ctx);
        batch = llama_batch_ext_init(ctx);
        check(batch);
        vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    }
    ~run() {
        llama_batch_ext_free(batch);
        llama_free(ctx);
        llama_model_free(model);
    }
    void clear() { llama_memory_clear(llama_get_memory(ctx), true); }
    std::vector<float> eval(const std::vector<llama_token> &tokens, llama_pos p) {
        if (tokens.size() > 2048) {
            std::vector<float> last;
            for (size_t start=0; start<tokens.size(); start+=2048) {
                auto end = std::min(tokens.size(), start+2048);
                last = eval({tokens.begin()+start, tokens.begin()+end}, p+start);
                fprintf(stderr, "%s %zu/%zu\n", label, end, tokens.size());
            }
            return last;
        }
        llama_batch_ext_clear(batch);
        int idx = -1;
        for (auto t: tokens) {
            idx = llama_batch_ext_add_token(batch, 0, t);
            check(idx >= 0 && llama_batch_ext_set_pos(batch, idx, &p));
            ++p;
        }
        check(llama_batch_ext_set_output_logits(batch, idx, true));
        check(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0);
        auto logits = llama_get_logits_ith(ctx, -1);
        check(logits);
        return {logits, logits + vocab};
    }
};
static int top(const std::vector<float> &v) {
    return std::max_element(v.begin(), v.end()) - v.begin();
}
static double nmse(const std::vector<float> &a, const std::vector<float> &b) {
    double error = 0, norm = 0;
    check(a.size() == b.size());
    for (size_t i=0; i<a.size(); i++) {
        double delta = a[i]-b[i];
        error += delta*delta;
        norm += double(a[i])*a[i];
    }
    check(norm>0 && std::isfinite(error));
    return error/norm;
}
// Compare probabilities on the same history, independent of a common logit offset.
static void distances(const std::vector<float>& a, const std::vector<float>& b) {
    double ma = 0, mb = 0, za = 0, zb = 0;
    const double ta = a[top(a)], tb = b[top(b)];
    for (size_t i=0; i<a.size(); ++i) {
        ma += a[i]; mb += b[i];
        za += std::exp(a[i]-ta); zb += std::exp(b[i]-tb);
    }
    ma /= a.size(); mb /= b.size();
    double delta = 0, norm = 0, tv = 0;
    for (size_t i=0; i<a.size(); ++i) {
        double x = a[i]-ma, y = b[i]-mb;
        delta += (x-y)*(x-y); norm += x*x;
        tv += std::abs(std::exp(a[i]-ta)/za - std::exp(b[i]-tb)/zb);
    }
    check(norm > 0 && std::isfinite(tv));
    printf(",%.9g,%.9g,%.9g", mb-ma, delta/norm, tv/2);
}
// Diagnostic for the contiguous 16-layer FP16 Llama 3.2 1B cache only.
template<class Restore, class Save>
static void isolate_cache(run &cpu, int n, const std::vector<uint8_t> &base,
                          const std::vector<uint8_t> &accel, Restore restore, Save save,
                          const std::vector<llama_token> &history,
                          const std::vector<std::vector<float>> &ref) {
    const size_t bytes = size_t(n)*1024;
    const size_t stride = bytes + 12;
    check(base.size() == accel.size() && base.size() > 32*stride);
    const size_t start = base.size() - 32*stride;
    check(std::equal(base.begin(), base.begin()+start, accel.begin()));
    auto offset = [&](int j) { return start + j*stride + 12; };
    for (int j=0; j<32; ++j) {
        const size_t off = offset(j);
        for (const auto *data : {&base, &accel}) {
            int32_t type;
            uint64_t row;
            std::memcpy(&type, data->data()+off-12, 4);
            std::memcpy(&row, data->data()+off-8, 8);
            check(type == GGML_TYPE_F16 && row == 1024);
        }
        double err = 0, norm = 0;
        size_t changed = 0;
        for (size_t i=off; i<off+bytes; i+=2) {
            ggml_fp16_t bits_a, bits_b;
            std::memcpy(&bits_a, base.data()+i, 2);
            std::memcpy(&bits_b, accel.data()+i, 2);
            const double a = ggml_fp16_to_fp32(bits_a);
            const double delta = a - ggml_fp16_to_fp32(bits_b);
            changed += delta != 0;
            err += delta*delta;
            norm += a*a;
        }
        check(norm > 0 && std::isfinite(err));
        fprintf(stderr,"KV,%c,%d,%zu,%zu,%.10g\n", j<16?'K':'V', j%16, changed, bytes/2, err/norm);
    }
    restore(accel);
    check(save(cpu) == accel);
    fprintf(stderr,"KV_ROUNDTRIP,exact\n");
    for (int test=0; test<6; ++test) {
        auto trial = accel;
        for (int j=0; j<32; ++j) {
            if (test<2 ? j/16 != test : (j%16)/4 != test-2) continue;
            std::copy_n(base.data()+offset(j), bytes, trial.data()+offset(j));
        }
        restore(trial);
        const char *labels[] = {"keys", "values", "0-3", "4-7", "8-11", "12-15"};
        for (int i=0; i<8; ++i) {
            auto out = cpu.eval({history[i]}, n+i);
            fprintf(stderr,"SWAP,%s,%d,%.10g,%d\n",labels[test],i+1,nmse(ref[i+1],out),top(ref[i+1])==top(out));
        }
    }
}

// Hold token history fixed and test the CPU serializer separately from device prefill.
static bool trace_handoff(run &cpu, run &device, const std::vector<llama_token> &prompt, const char *task = nullptr) {
    auto save = [](run &source) {
        std::vector<uint8_t> data(llama_state_seq_get_size(source.ctx, 0));
        check(!data.empty() && llama_state_seq_get_data(source.ctx, data.data(), data.size(), 0) == data.size());
        return data;
    };
    auto restore = [&](const std::vector<uint8_t> &data) {
        cpu.clear();
        check(llama_state_seq_set_data(cpu.ctx, data.data(), data.size(), 0) == data.size());
    };
    const int n = prompt.size();
    std::vector<std::vector<float>> reference{cpu.eval(prompt, 0)};
    auto state = save(cpu);
    std::vector<llama_token> history;
    for (int i = 0; i < 8; ++i) {
        history.push_back(top(reference.back()));
        reference.push_back(cpu.eval({history.back()}, n+i));
    }
    if (!task) puts("tokens,source,step,nmse,top_match,shift,centered,tv");
    bool valid = true;
    auto report = [&](const char *source, int step, const std::vector<float> &actual) {
        const auto &ref = reference[step];
        const double error = nmse(ref, actual);
        valid &= error < 0.001;
        if (task) {
            printf("%s,", task);
            valid &= top(ref) == top(actual) && (std::strcmp(source, "cpu") != 0 || error == 0);
        }
        printf("%d,%s,%d,%.9g,%d", n, source, step, error, top(ref) == top(actual));
        if (top(ref) != top(actual)) {
            const int a = top(ref), b = top(actual);
            fprintf(stderr, "rank flip step=%d cpu_id=%d restored_id=%d cpu_gap=%.9g restored_gap=%.9g\n",
                    step, a, b, ref[a]-ref[b], actual[b]-actual[a]);
        }
        distances(ref, actual);
        puts("");
        fflush(stdout);
    };
    restore(state);
    for (int i = 0; i < 8; ++i) {
        report("cpu", i+1, cpu.eval({history[i]}, n+i));
    }
    cpu.clear();
    uint64_t before[7]{}, after[7]{};
    if (lab_snapshot) lab_snapshot(before);
    const auto start = clock_type::now();
    const auto device_logits = device.eval(prompt, 0);
    const double prefill_ms = elapsed(start);
    if (lab_snapshot) {
        lab_snapshot(after);
        fprintf(stderr, "counter,%s,%d,%.4f", task ? task : "single", n, prefill_ms);
        for (int i=0; i<7; ++i) fprintf(stderr, ",%llu", (unsigned long long)(after[i]-before[i]));
        fprintf(stderr, "\n");
        check(after[6] > before[6]);
    }
    report("device", 0, device_logits);
    const auto exported = save(device);
    if (std::getenv("LAB_ISOLATE_KV")) {
        isolate_cache(cpu, n, state, exported, restore, save, history, reference);
    }
    restore(exported);
    for (int i = 0; i < 8; ++i) {
        report("device", i+1, cpu.eval({history[i]}, n+i));
    }
    if (std::getenv("LAB_GENERATE")) {
        // Greedy first token comes from the corresponding prefill. Each continuation
        // consumes only its own choices, starting from its own restored cache.
        auto generate = [&](const char *kind, const std::vector<uint8_t> &cache, const std::vector<float> &initial) {
            restore(cache);
            std::vector<llama_token> ids;
            auto next = top(initial);
            for (int i=0; i<128; ++i) {
                ids.push_back(next);
                if (llama_vocab_is_eog(llama_model_get_vocab(cpu.model), next) || i == 127) break;
                next = top(cpu.eval({next}, n+i));
            }
            fprintf(stderr, "generated,%s,%d,%s", task ? task : "single", n, kind);
            for (auto token : ids) fprintf(stderr, ",%d", token);
            fprintf(stderr, "\n");
            return ids;
        };
        const auto expected = generate("cpu", state, reference.front());
        const auto actual = generate("hybrid", exported, device_logits);
        valid &= actual == expected;
    }
    return valid;
}

int main(int argc, char **argv) {
    if (argc != 2 && argc != 4) return 2;
    if (const char * path = std::getenv("LAB_BACKEND_DIR")) {
        ggml_backend_load_all_from_path(path);
    } else {
        ggml_backend_load_all();
    }
    llama_backend_init();
    const bool control = argc == 4 && std::string(argv[2]) == "cpu-control";
    auto dev = control ? nullptr : ggml_backend_dev_by_name(argc == 4 ? argv[2] : "GPUOpenCL");
    check(control || dev);
    struct cleanup { ~cleanup() { llama_backend_free(); } } cleanup_backend;
    bool valid = true;
    {
        run cpu(argv[1], nullptr), gpu(argv[1], dev);
        if (std::getenv("LAB_OP_TRACE")) {
            check(argc == 4 && dev);
            std::ifstream input(argv[3]);
            std::vector<llama_token> prompt(512);
            for (auto &id : prompt) check(bool(input >> id) && id >= 0 && id < cpu.vocab);
            const bool blocks = std::getenv("LAB_BLOCKS") != nullptr;
            for (int pass = 0; pass < (blocks ? 3 : 1); ++pass) {
                if (blocks) {
                    replay = pass == 2;
                    reset_blocks = pass == 1;
                    recorded.clear();
                    compared = 0;
                    cpu.clear();
                    gpu.clear();
                }
                printf("index,name,op,buffer,elements,changed,nmse,max_abs%s\n", replay ? ",weights,checked_inputs" : "");
                fflush(stdout);
                cpu.eval(prompt, 0);
                gpu.eval(prompt, 0);
                check(!unmatched && compared > 0 && compared == recorded.size());
            }
            return 0;
        }
        const bool diagnostic = std::getenv("LAB_DIAGNOSTIC") != nullptr;
        if (std::getenv("LAB_TRACE_HANDOFF")) {
            check(argc == 4);
            if (std::getenv("LAB_SUITE")) {
                std::ifstream input(argv[3]);
                puts("task,tokens,source,step,nmse,top_match,shift,centered,tv");
                const bool extra = std::getenv("LAB_EXTENDED") != nullptr;
                const char *tasks[] = {"document", "code", "reason", "api", "bench", "graph"};
                for (int i = 0; i < (extra ? 9 : 3); ++i) {
                    const auto task = tasks[(extra ? 3 : 0) + i % 3];
                    std::vector<llama_token> prompt(2048 << (i / 3));
                    for (auto &token : prompt) check(bool(input >> token) && token >= 0 && token < cpu.vocab);
                    cpu.clear();
                    gpu.clear();
                    valid &= trace_handoff(cpu, gpu, prompt, task);
                }
                input >> std::ws;
                check(input.eof());
                return valid ? 0 : 1;
            }
            std::ifstream input(argv[3]);
            const bool api = std::getenv("LAB_API8K") != nullptr;
            std::vector<llama_token> prompt(api ? 8192 : std::getenv("LAB_LONG") ? 16384 : 2048);
            for (auto &token : prompt) {
                check(bool(input >> token) && token >= 0 && token < cpu.vocab);
            }
            input >> std::ws;
            check(input.eof());
            if (api) puts("task,tokens,source,step,nmse,top_match,shift,centered,tv");
            return trace_handoff(cpu, gpu, prompt, api ? "api" : nullptr) ? 0 : 1;
        }
        printf("tokens,round,cpu_ms,gpu_ms,transfer_ms,bytes,pp_nmse,pp_top_match,next_nmse,next_top_match,cpu_next_ms,hybrid_next_ms,rss_kib");
        puts(diagnostic ? ",pp_shift,pp_centered,pp_tv,next_shift,next_centered,next_tv" : "");
        std::ifstream prompts;
        if (argc == 4) {
            prompts.open(argv[3]);
            check(prompts.good());
        }
        const std::vector<int> lengths = std::getenv("LAB_SHORT_CONTROL") ?
            std::vector<int>{64} : std::getenv("LAB_LONG") ?
            std::vector<int>{16384, 32768} : std::vector<int>{64, 512, 1024, 2048};
        for (int n : lengths) {
            std::vector<llama_token> x(n);
            for (int j=0; j<n; j++) {
                if (argc == 4) {
                    check(bool(prompts >> x[j]) && x[j] >= 0 && x[j] < cpu.vocab);
                } else {
                    x[j] = 100 + (j*73)%8000;
                }
            }
            for (int r=0; r<(diagnostic ? 1 : 4); r++) {
                cpu.clear(); gpu.clear();
                auto t = clock_type::now();
                auto ref = cpu.eval(x, 0);
                double host = elapsed(t);
                auto id = top(ref);
                t = clock_type::now();
                auto next = cpu.eval({id}, n);
                double decode = elapsed(t);
                cpu.clear();
                uint64_t snapshot[7]{};
                const bool sample = lab_snapshot && std::getenv("LAB_SYNC_PROFILE");
                if (sample) lab_snapshot(snapshot);
                t = clock_type::now();
                auto out = gpu.eval(x, 0);
                double device = elapsed(t);
                if (sample) lab_snapshot(snapshot);
                t = clock_type::now();
                std::vector<uint8_t> state(llama_state_seq_get_size(gpu.ctx, 0));
                check(!state.empty() && llama_state_seq_get_data(gpu.ctx, state.data(), state.size(), 0)==state.size());
                check(llama_state_seq_set_data(cpu.ctx, state.data(), state.size(), 0)==state.size());
                double transfer = elapsed(t);
                t = clock_type::now();
                auto restored = cpu.eval({id}, n);
                double hybrid = elapsed(t);
                double a = nmse(ref,out), b = nmse(next,restored);
                valid &= a < 0.001 && b < 0.001;
                long pages = 0, rss = 0;
                std::ifstream("/proc/self/statm") >> pages >> rss;
                printf("%d,%d,%.3f,%.3f,%.3f,%zu,%.9g,%d,%.9g,%d,%.3f,%.3f,%ld",
                       n,r,host,device,transfer,state.size(),a,id==top(out),b,top(next)==top(restored),
                       decode,hybrid,rss*sysconf(_SC_PAGESIZE)/1024);
                if (diagnostic) { distances(ref,out); distances(next,restored); }
                puts("");
                fflush(stdout);
            }
        }
    }
    return valid ? 0 : 1;
}
