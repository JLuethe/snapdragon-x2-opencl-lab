// Pinned b12973 internal CPU API. Measure identical quantized inputs with both layouts.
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
extern ggml_backend_buffer_type_t ggml_backend_cpu_repack_buffer_type();
extern "C" void quantize_row_q4_K_ref(const float*,void*,int64_t);
using Clock=std::chrono::steady_clock;
struct Graph {
    ggml_context *weights,*ctx;
    ggml_backend_buffer_t data,buf;
    ggml_cgraph *graph;
    ggml_tensor *y;
    std::vector<float> output;
    Graph(ggml_backend_t be,int m,int k,int n,const unsigned char *bytes,const float *input,bool packed){
        weights=ggml_init({1<<20,nullptr,true});
        auto w=ggml_new_tensor_2d(weights,GGML_TYPE_Q4_K,k,m);
        data=ggml_backend_alloc_ctx_tensors_from_buft(weights,packed?
            ggml_backend_cpu_repack_buffer_type():ggml_backend_cpu_buffer_type());
        assert(data && (!packed || w->extra));
        ggml_backend_tensor_set(w,bytes,0,ggml_nbytes(w));
        ctx=ggml_init({1<<20,nullptr,true});
        auto x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,n);
        y=ggml_mul_mat(ctx,w,x);
        graph=ggml_new_graph_custom(ctx,32,false);
        ggml_build_forward_expand(graph,y);
        buf=ggml_backend_alloc_ctx_tensors(ctx,be);
        assert(buf);
        ggml_backend_tensor_set(x,input,0,ggml_nbytes(x));
        output.resize(m*n);
    }
    double run(ggml_backend_t be){
        auto t=Clock::now();
        assert(ggml_backend_graph_compute(be,graph)==GGML_STATUS_SUCCESS);
        double us=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
        ggml_backend_tensor_get(y,output.data(),0,ggml_nbytes(y));
        return us;
    }
    ~Graph(){
        ggml_backend_buffer_free(buf);
        ggml_backend_buffer_free(data);
        ggml_free(ctx);ggml_free(weights);
    }
};
int main(){
    assert(getenv("X2_SME_PANEL"));
    auto be=ggml_backend_cpu_init();
    ggml_backend_cpu_set_n_threads(be,4);
    std::mt19937 random(814);
    puts("m,k,n,pair,packed_us,plain_panel_us,nmse,changed");
    for(auto [m,k]:{std::pair{256,1536},{512,2048},{1536,1536},{8960,1536},{1536,8960}}){
        std::vector<float> row(k),x(k*128);
        size_t stride=ggml_row_size(GGML_TYPE_Q4_K,k);
        std::vector<unsigned char> w(m*stride);
        auto value=[&](){return (int(random()%4097)-2048)/1024.f;};
        for(float &f:x)f=value();
        for(int j=0;j<m;j++){
            for(float &f:row)f=value();
            quantize_row_q4_K_ref(row.data(),w.data()+stride*j,k);
        }
        for(int n:{1,32,64,128}){
            Graph a(be,m,k,n,w.data(),x.data(),true),b(be,m,k,n,w.data(),x.data(),false);
            for(int i=-1;i<4;i++){
                double u,v;
                if(i%2){v=b.run(be);u=a.run(be);}else{u=a.run(be);v=b.run(be);}
                int changed=0;
                double power=0,err=0;
                for(int j=0;j<m*n;j++){
                    double f=a.output[j],g=b.output[j];
                    power+=f*f;err+=(f-g)*(f-g);
                    changed+=f!=g;
                }
                assert(power>0 && err/power<1e-9);
                if(i>=0)printf("%d,%d,%d,%d,%.3f,%.3f,%.9g,%d\n",m,k,n,i,u,v,err/power,changed);
            }
            fflush(stdout);
        }
    }
    ggml_backend_free(be);
}
