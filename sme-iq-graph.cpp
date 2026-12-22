#include <cstring>
#include "ggml-alloc.h"
#include <algorithm>
// Test the same graph with the opt-in path toggled between calls.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>
#include <random>
extern "C" void quantize_row_iq4_nl_ref(const float*,void*,int64_t);
extern "C" void quantize_row_iq4_xs_ref(const float*,void*,int64_t);
int main(){
    bool reuse=getenv("X2_IQ_COMPARE") && *getenv("X2_IQ_COMPARE");
    bool paired=getenv("X2_IQ_PAIR")!=nullptr;
    bool edges=getenv("X2_IQ_EDGES")!=nullptr;
    bool sustained=getenv("X2_IQ_SUSTAINED")!=nullptr;
    if(sustained)assert(reuse && !edges && !paired);
    bool packed=getenv("X2_IQ_REPACK")!=nullptr;
    bool native=getenv("X2_NL_NATIVE")!=nullptr;
    if(native)assert(packed);
    bool fallback=getenv("X2_IQ_FALLBACK")!=nullptr;
    if(fallback)assert(native);
    if(packed)assert(sustained);
    auto be=ggml_backend_cpu_init();
    ggml_backend_buffer_type_t repack=nullptr;
    if(packed){
        auto reg=ggml_backend_cpu_reg();
        auto extra=reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
            ggml_backend_reg_get_proc_address(reg,"ggml_backend_dev_get_extra_bufts"));
        assert(extra);
        auto types=extra(ggml_backend_reg_dev_get(reg,0));
        while(*types && strcmp(ggml_backend_buft_name(*types),"CPU_REPACK"))++types;
        repack=*types;
        assert(repack);
    }
    std::mt19937 rng(817);
    puts(reuse && paired ? "format,threads,m,k,n,pair,uncached_us,candidate_us,changed" : "format,threads,m,k,n,pair,stock_us,candidate_us,changed");
    for(auto type:{GGML_TYPE_IQ4_NL,GGML_TYPE_IQ4_XS})for(int threads:{1,3}){
        if(packed && type!=GGML_TYPE_IQ4_NL)continue;
        if(sustained && !fallback && threads!=3)continue;
        ggml_backend_cpu_set_n_threads(be,threads);
        for(int k:{256,320,1536,2048,4096,4352})for(int n:{1,31,32,64,96}){
            if(k>2048 && !edges && (!reuse || k>4096))continue;
            if(edges && (k==320 || n<32))continue;
            if(k==320 && type==GGML_TYPE_IQ4_XS)continue;
            if(reuse && !fallback && (k==320 || n<64))continue;
            int m=n==31 || (n==64 && k==256)?40:96;
            if(reuse)m=192;
            if(fallback){
                if(k!=1536 && k!=256)continue;
                m=n==32?384:768;
            }else if(sustained){
                if(k<1536)continue;
                m=768;
            }
            if(edges)m=k==1536?128:96;
            auto ctx=ggml_init({1<<20,nullptr,true});
            auto w=ggml_new_tensor_2d(ctx,type,k,m);
            auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,n);
            auto y=ggml_mul_mat(ctx,w,x);
            auto graph=ggml_new_graph_custom(ctx,32,false);
            ggml_build_forward_expand(graph,y);
            auto refctx=packed?ggml_init({1<<20,nullptr,true}):nullptr;
            auto rw=packed?ggml_new_tensor_2d(refctx,type,k,m):nullptr;
            auto rb=packed?ggml_backend_alloc_ctx_tensors_from_buft(refctx,repack):nullptr;
            if(packed)assert(rb && rw->extra);
            auto ry=packed?ggml_mul_mat(ctx,rw,x):y;
            auto rg=packed?ggml_new_graph_custom(ctx,32,false):graph;
            if(packed)ggml_build_forward_expand(rg,ry);
            auto buf=ggml_backend_alloc_ctx_tensors(ctx,be);
            assert(buf);
            std::vector<float> src(k*m),in(k*n),a(m*n),b(m*n);
            std::vector<unsigned char> bytes(ggml_nbytes(w));
            for(int j=k;j<m*k;j++)src[j]=(int(rng()%4097)-2048)/1024.f;
            for(int j=0;j<n*k;j++)in[j]=(int(rng()%4097)-2048)/2048.f;
            (type==GGML_TYPE_IQ4_XS?quantize_row_iq4_xs_ref:quantize_row_iq4_nl_ref)(src.data(),bytes.data(),k*m);
            ggml_backend_tensor_set(w,bytes.data(),0,bytes.size());
            if(packed)ggml_backend_tensor_set(rw,bytes.data(),0,bytes.size());
            ggml_backend_tensor_set(x,in.data(),0,ggml_nbytes(x));
            for(int pair=-1;pair<(fallback?6:sustained?160:reuse?10:4);pair++){
                if(reuse){
                    for(float &f:in)f=(int(rng()%4097)-2048)/2048.f;
                    ggml_backend_tensor_set(x,in.data(),0,ggml_nbytes(x));
                    if(pair==4){
                        std::reverse(src.begin(),src.end());
                        (type==GGML_TYPE_IQ4_XS?quantize_row_iq4_xs_ref:quantize_row_iq4_nl_ref)(src.data(),bytes.data(),k*m);
                        ggml_backend_tensor_set(w,bytes.data(),0,bytes.size());
                        if(packed)ggml_backend_tensor_set(rw,bytes.data(),0,bytes.size());
                    }
                }
                double times[2];
                for(int h=0;h<2;h++){
                    int mode=h^(pair&1);
                    if((reuse || edges) && mode)setenv("X2_IQ_REUSE","1",1);
                    else unsetenv("X2_IQ_REUSE");
                    if(mode || (reuse && paired))setenv("X2_SME_PANEL","1",1);
                    else unsetenv("X2_SME_PANEL");
                    // Poison both calls to detect skipped writes on the reused graph.
                    ggml_backend_tensor_memset(mode&&!native?y:ry,255,0,ggml_nbytes(y));
                    auto start=std::chrono::steady_clock::now();
                    assert(ggml_backend_graph_compute(be,mode&&!native?graph:rg)==GGML_STATUS_SUCCESS);
                    times[mode]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
                    ggml_backend_tensor_get(mode&&!native?y:ry,(mode?b:a).data(),0,ggml_nbytes(y));
                }
                int changed=0;
                for(int j=0;j<n*m;j++){
                    assert(std::isfinite(a[j]) && std::isfinite(b[j]));
                    changed+=a[j]!=b[j];
                }
                if(pair>=0 || changed)printf("%s,%d,%d,%d,%d,%d,%.3f,%.3f,%d\n",ggml_type_name(type),threads,m,k,n,pair,times[0],times[1],changed);
                if(changed)return 2;
            }
            ggml_backend_buffer_free(buf);
            if(rb)ggml_backend_buffer_free(rb);
            if(refctx)ggml_free(refctx);
            ggml_free(ctx);
        }
    }
    ggml_backend_free(be);
}
