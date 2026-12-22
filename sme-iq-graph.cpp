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
    auto be=ggml_backend_cpu_init();
    std::mt19937 rng(817);
    puts(reuse && paired ? "format,threads,m,k,n,pair,uncached_us,candidate_us,changed" : "format,threads,m,k,n,pair,stock_us,candidate_us,changed");
    for(auto type:{GGML_TYPE_IQ4_NL,GGML_TYPE_IQ4_XS})for(int threads:{1,3}){
        ggml_backend_cpu_set_n_threads(be,threads);
        for(int k:{256,320,1536,2048,4096,4352})for(int n:{1,31,32,64,96}){
            if(k>2048 && !edges && (!reuse || k>4096))continue;
            if(edges && (k==320 || n<32))continue;
            if(k==320 && type==GGML_TYPE_IQ4_XS)continue;
            if(reuse && (k==320 || n<64))continue;
            int m=n==31 || (n==64 && k==256)?40:96;
            if(reuse)m=192;
            if(edges)m=k==1536?128:96;
            auto ctx=ggml_init({1<<20,nullptr,true});
            auto w=ggml_new_tensor_2d(ctx,type,k,m);
            auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,n);
            auto y=ggml_mul_mat(ctx,w,x);
            auto graph=ggml_new_graph_custom(ctx,32,false);
            ggml_build_forward_expand(graph,y);
            auto buf=ggml_backend_alloc_ctx_tensors(ctx,be);
            assert(buf);
            std::vector<float> src(k*m),in(k*n),a(m*n),b(m*n);
            std::vector<unsigned char> bytes(ggml_nbytes(w));
            for(int j=k;j<m*k;j++)src[j]=(int(rng()%4097)-2048)/1024.f;
            for(int j=0;j<n*k;j++)in[j]=(int(rng()%4097)-2048)/2048.f;
            (type==GGML_TYPE_IQ4_XS?quantize_row_iq4_xs_ref:quantize_row_iq4_nl_ref)(src.data(),bytes.data(),k*m);
            ggml_backend_tensor_set(w,bytes.data(),0,bytes.size());
            ggml_backend_tensor_set(x,in.data(),0,ggml_nbytes(x));
            for(int pair=-1;pair<(reuse?10:4);pair++){
                if(reuse){
                    for(float &f:in)f=(int(rng()%4097)-2048)/2048.f;
                    ggml_backend_tensor_set(x,in.data(),0,ggml_nbytes(x));
                    if(pair==4){
                        std::reverse(src.begin(),src.end());
                        (type==GGML_TYPE_IQ4_XS?quantize_row_iq4_xs_ref:quantize_row_iq4_nl_ref)(src.data(),bytes.data(),k*m);
                        ggml_backend_tensor_set(w,bytes.data(),0,bytes.size());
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
                    ggml_backend_tensor_memset(y,255,0,ggml_nbytes(y));
                    auto start=std::chrono::steady_clock::now();
                    assert(ggml_backend_graph_compute(be,graph)==GGML_STATUS_SUCCESS);
                    times[mode]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
                    ggml_backend_tensor_get(y,(mode?b:a).data(),0,ggml_nbytes(y));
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
            ggml_free(ctx);
        }
    }
    ggml_backend_free(be);
}
