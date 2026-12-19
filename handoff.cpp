#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>

using clock_type = std::chrono::steady_clock;
static double elapsed(clock_type::time_point start) {
    return std::chrono::duration<double, std::milli>(clock_type::now()-start).count();
}
static void check(bool ok) {
    if (!ok) throw std::runtime_error("llama.cpp operation failed");
}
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
        model = llama_model_load_from_file(path, m);
        check(model);
        auto c = llama_context_default_params();
        c.n_ctx = std::getenv("LAB_LONG") ? 33792 : 4096;
        c.n_batch = 2048;
        c.n_threads = c.n_threads_batch = 12;
        c.offload_kqv = c.op_offload = dev != nullptr;
        c.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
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
    bool valid = true;
    {
        run cpu(argv[1], nullptr), gpu(argv[1], dev);
        const bool diagnostic = std::getenv("LAB_DIAGNOSTIC") != nullptr;
        printf("tokens,round,cpu_ms,gpu_ms,transfer_ms,bytes,pp_nmse,pp_top_match,next_nmse,next_top_match,cpu_next_ms,hybrid_next_ms,rss_kib");
        puts(diagnostic ? ",pp_shift,pp_centered,pp_tv,next_shift,next_centered,next_tv" : "");
        std::ifstream prompts;
        if (argc == 4) {
            prompts.open(argv[3]);
            check(prompts.good());
        }
        const std::vector<int> lengths = std::getenv("LAB_LONG") ?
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
                t = clock_type::now();
                auto out = gpu.eval(x, 0);
                double device = elapsed(t);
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
    llama_backend_free();
    return valid ? 0 : 1;
}
