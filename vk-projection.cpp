#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <chrono>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <random>
#include <vector>
static void check(bool ok){if(!ok)std::abort();}
struct Matrix {
    std::vector<unsigned char> bytes;
    ggml_type type;
    int k,m;
    Matrix(const char *path,const char *name){
        ggml_context *meta=nullptr;
        auto f=gguf_init_from_file(path,{true,&meta});
        check(f && meta);
        auto idx=gguf_find_tensor(f,name);
        auto t=ggml_get_tensor(meta,name);
        check(idx>=0 && t && ggml_is_matrix(t) && ggml_nbytes(t)<32*1024*1024);
        type=t->type;k=t->ne[0];m=t->ne[1];
        bytes.resize(ggml_nbytes(t));
        std::ifstream src(path,std::ios::binary);
        src.seekg(gguf_get_data_offset(f)+gguf_get_tensor_offset(f,idx));
        src.read((char*)bytes.data(),bytes.size());
        check(src.good());
        gguf_free(f);ggml_free(meta);
    }
};
static double duration;
static std::vector<float> eval(ggml_backend_t be,const Matrix &a,const std::vector<float>& x,bool fp32){
    int n=x.size()/a.k;
    auto ctx=ggml_init({1024*1024,nullptr,true});check(ctx);
    auto w=ggml_new_tensor_2d(ctx,a.type,a.k,a.m);
    auto v=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,a.k,n);
    auto y=ggml_mul_mat(ctx,w,v);
    if(fp32)check(ggml_prec_set_acc(y,GGML_PREC_F32));
    check(ggml_backend_dev_supports_op(ggml_backend_get_device(be),y));
    auto graph=ggml_new_graph_custom(ctx,32,false);
    ggml_build_forward_expand(graph,y);
    auto buf=ggml_backend_alloc_ctx_tensors(ctx,be);check(buf);
    ggml_backend_tensor_set(w,a.bytes.data(),0,a.bytes.size());
    ggml_backend_tensor_set(v,x.data(),0,x.size()*4);
    std::vector<float> out(n*a.m);
    check(ggml_backend_graph_compute(be,graph)==GGML_STATUS_SUCCESS);
    if(std::getenv("LAB_TRANSFERS")){
        auto reference=out;
        ggml_backend_tensor_get(y,reference.data(),0,reference.size()*sizeof(float));
        double samples[7];
        for(double &time:samples){
            auto start=std::chrono::steady_clock::now();
            ggml_backend_tensor_set(v,x.data(),0,x.size()*sizeof(float));
            check(ggml_backend_graph_compute(be,graph)==GGML_STATUS_SUCCESS);
            ggml_backend_tensor_get(y,out.data(),0,out.size()*sizeof(float));
            ggml_backend_synchronize(be);
            time=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
            check(out==reference);
        }
        std::sort(samples,samples+7);
        duration=samples[3];
    }else if(std::getenv("LAB_TIMED")){
        double samples[7];
        for(double &time:samples){
            auto start=std::chrono::steady_clock::now();
            check(ggml_backend_graph_compute(be,graph)==GGML_STATUS_SUCCESS);
            ggml_backend_synchronize(be);
            time=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        }
        std::sort(samples,samples+7);
        duration=samples[3];
    }
    ggml_backend_tensor_get(y,out.data(),0,out.size()*4);
    ggml_backend_buffer_free(buf);ggml_free(ctx);
    return out;
}
int main(int argc,char **argv){
    check(argc>=4 && (!std::getenv("LAB_TRANSFERS") || std::getenv("LAB_TIMED")));
    ggml_backend_load_all();
    bool cl=std::getenv("LAB_CL")!=nullptr;
    auto dev=ggml_backend_dev_by_name(cl?"GPUOpenCL":"Vulkan0");check(dev);
    auto be=ggml_backend_dev_init(dev,nullptr);check(be);
    auto host=ggml_backend_cpu_init();check(host);
    ggml_backend_cpu_set_n_threads(host,2);
    std::mt19937 rng(1703);
    if(std::getenv("LAB_TIMED"))puts("model,matrix,format,k,rows,columns,backend,cpu_us,gpu_us,nmse");
    else puts("model,matrix,format,k,rows,columns,default_nmse,fp32_nmse,changed");
    for(int arg=3;arg<argc;arg++){
        Matrix w(argv[1],argv[arg]);
        for(int n:{1,16,64}){
            std::vector<float> x(n*w.k);
            for(auto &f:x)f=(int(rng()%4097)-2048)/1024.f;
            const bool reverse=std::getenv("LAB_REVERSE")!=nullptr;
            auto ref=eval(reverse?be:host,w,x,reverse && !cl && std::getenv("LAB_ACC32"));
            double cpu=duration;
            auto a=eval(reverse?host:be,w,x,!reverse && !cl && std::getenv("LAB_ACC32"));
            double gpu=duration;
            if(reverse){ref.swap(a);std::swap(cpu,gpu);}
            auto b=cl || std::getenv("LAB_TIMED")?a:eval(be,w,x,true);
            double power=0,ea=0,eb=0;
            int changed=0;
            for(size_t j=0;j<a.size();j++){
                power+=double(ref[j])*ref[j];
                ea+=std::pow(a[j]-ref[j],2);eb+=std::pow(b[j]-ref[j],2);
                changed+=a[j]!=b[j];
            }
            if(std::getenv("LAB_TIMED"))printf("%s,%s,%s,%d,%d,%d,%s,%.2f,%.2f,%.10g\n",
                argv[2],argv[arg],ggml_type_name(w.type),w.k,w.m,n,cl?"OpenCL":std::getenv("LAB_ACC32")?"VulkanFP32":"Vulkan",cpu,gpu,ea/power);
            else printf("%s,%s,%s,%d,%d,%d,%.10g,%.10g,%d\n",argv[2],argv[arg],ggml_type_name(w.type),w.k,w.m,n,ea/power,eb/power,changed);
            fflush(stdout);
            if(!(power>0 && ea/power<.001 && eb/power<.001))return 3;
        }
    }
    ggml_backend_free(be);ggml_backend_free(host);
}
