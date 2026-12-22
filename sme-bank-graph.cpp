#include <algorithm>
#include <cstring>
#include "ggml-alloc.h"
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
extern "C" void quantize_row_q4_K_ref(const float*,void*,int64_t);
extern "C" void quantize_row_q5_K_ref(const float*,void*,int64_t);
extern "C" void quantize_row_q6_K_ref(const float*,void*,int64_t);
int main(){
    bool packed=getenv("X2_PACKED_BASE")!=nullptr;
    bool fused=getenv("X2_FUSED_TILE")!=nullptr;
    bool sustained=getenv("X2_SUSTAINED")!=nullptr;
    bool wide=getenv("X2_BANK_WIDE")!=nullptr;
    if(sustained)assert(wide && packed && !fused);
    auto be=ggml_backend_cpu_init();
    std::mt19937 rng(getenv("X2_BANK_REPEAT")?41961:getenv("X2_BANK_SELECT") && *getenv("X2_BANK_SELECT")?9181:817);
    auto reg=ggml_backend_cpu_reg();
    auto extra=reinterpret_cast<ggml_backend_dev_get_extra_bufts_t>(
        ggml_backend_reg_get_proc_address(reg,"ggml_backend_dev_get_extra_bufts"));
    assert(extra);
    auto types=extra(ggml_backend_reg_dev_get(reg,0));
    while(*types && strcmp(ggml_backend_buft_name(*types),"CPU_REPACK"))++types;
    assert(*types);
    puts("format,threads,m,k,n,pair,stock_us,candidate_us,changed");
    for(auto type:{GGML_TYPE_Q4_K,GGML_TYPE_Q5_K,GGML_TYPE_Q6_K})for(int threads:{1,3,4}){
        if(wide!=(threads==4))continue;
        ggml_backend_cpu_set_n_threads(be,threads);
        for(int k:{256,1024,4096,4352})for(int n:{1,4,8,16,28,31,32,36,60,64,96})for(int width:{96,160,1024,4096}){
            if(sustained && (width!=4096 || n!=96))continue;
            if(fused){
                if(width!=160 || k!=1024 || n==1 || n==31 || !wide || !packed)continue;
            }else{
            if(width==160 || (n!=1 && n!=31 && n!=32 && n!=64 && n!=96))continue;
            if(wide!=(width!=96) || (wide && (k!=4096 || n<64)))continue;
            if(packed && (k>4096 || n<32))continue;
            }
            int m=n==31?40:width;
            auto quantize=type==GGML_TYPE_Q4_K?quantize_row_q4_K_ref:type==GGML_TYPE_Q5_K?quantize_row_q5_K_ref:quantize_row_q6_K_ref;
            auto ctx=ggml_init({1<<20,nullptr,true});
            auto w=ggml_new_tensor_2d(ctx,type,k,m);
            auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,n);
            auto y=ggml_mul_mat(ctx,w,x);
            auto graph=ggml_new_graph_custom(ctx,32,false);
            ggml_build_forward_expand(graph,y);
            auto refctx=ggml_init({1<<20,nullptr,true});
            auto rw=ggml_new_tensor_2d(refctx,type,k,m);
            auto rb=packed?ggml_backend_alloc_ctx_tensors_from_buft(refctx,*types):nullptr;
            if(packed)assert(rb && rw->extra);
            auto ry=packed?ggml_mul_mat(ctx,rw,x):y;
            auto rg=ggml_new_graph_custom(ctx,32,false);
            ggml_build_forward_expand(rg,ry);
            auto buf=ggml_backend_alloc_ctx_tensors(ctx,be);
            assert(buf);
            std::vector<float> src(k*m),in(k*n),a(m*n),b(m*n);
            std::vector<unsigned char> bytes(ggml_nbytes(w));
            for(int j=k;j<m*k;j++)src[j]=(int(rng()%4097)-2048)/1024.f;
            for(int j=0;j<n*k;j++)in[j]=(int(rng()%4097)-2048)/2048.f;
            quantize(src.data(),bytes.data(),k*m);
            ggml_backend_tensor_set(w,bytes.data(),0,bytes.size());
            if(packed)ggml_backend_tensor_set(rw,bytes.data(),0,bytes.size());
            ggml_backend_tensor_set(x,in.data(),0,ggml_nbytes(x));
            for(int pair=-1;pair<(sustained?384:6);pair++){
                {
                    for(float &f:in)f=(int(rng()%4097)-2048)/2048.f;
                    ggml_backend_tensor_set(x,in.data(),0,ggml_nbytes(x));
                    if(pair==3){
                        std::reverse(src.begin(),src.end());
                        quantize(src.data(),bytes.data(),k*m);
                        ggml_backend_tensor_set(w,bytes.data(),0,bytes.size());
                        if(packed)ggml_backend_tensor_set(rw,bytes.data(),0,bytes.size());
                    }
                }
                double times[2];
                for(int h=0;h<2;h++){
                    int mode=h^(pair&1);
                    if(mode)setenv("X2_SME_PANEL","1",1);
                    else unsetenv("X2_SME_PANEL");
                    // Poison both calls to detect skipped writes on the reused graph.
                    auto target=mode?y:ry;
                    ggml_backend_tensor_memset(target,255,0,ggml_nbytes(y));
                    auto start=std::chrono::steady_clock::now();
                    assert(ggml_backend_graph_compute(be,mode?graph:rg)==GGML_STATUS_SUCCESS);
                    times[mode]=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
                    ggml_backend_tensor_get(target,(mode?b:a).data(),0,ggml_nbytes(y));
                }
                int changed=0;
                for(int j=0;j<n*m;j++){
                    assert(std::isfinite(a[j]) && std::isfinite(b[j]));
                    changed+=a[j]!=b[j];
                }
                if(pair>=0 || (changed && !packed))printf("%s,%d,%d,%d,%d,%d,%.3f,%.3f,%d\n",ggml_type_name(type),threads,m,k,n,pair,times[0],times[1],changed);
                if(changed && (!packed || sustained))return 2;
            }
            ggml_backend_buffer_free(buf);
            if(rb)ggml_backend_buffer_free(rb);
            ggml_free(refctx);
            ggml_free(ctx);
        }
    }
    ggml_backend_free(be);
}
