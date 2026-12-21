#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <fstream>
#include <vector>
#include <string>
#include <chrono>
#include <random>
#define OK(call) do {int rc=(call);if(rc){fprintf(stderr,"line %d error %d\n",__LINE__,rc); exit(1);}}while(0)
struct Block { _Float16 scale; unsigned char q[16]; };
static_assert(sizeof(Block)==18);
int main(){
    cl_platform_id p;
    cl_device_id gpu;
    OK(clGetPlatformIDs(1,&p,nullptr));
    OK(clGetDeviceIDs(p,CL_DEVICE_TYPE_GPU,1,&gpu,nullptr));
    cl_uint groups=0;
    OK(clGetDeviceInfo(gpu,CL_DEVICE_MAX_NUM_SUB_GROUPS,sizeof(groups),&groups,nullptr));
    if(!groups) return 3;
    int err;
    auto ctx=clCreateContext(nullptr,1,&gpu,nullptr,nullptr,&err);OK(err);
    auto q=clCreateCommandQueueWithProperties(ctx,gpu,nullptr,&err);OK(err);
    std::ifstream f(".lab/portable-mv.cl");
    std::string code((std::istreambuf_iterator<char>(f)),{});
    auto src=code.c_str();
    auto prog=clCreateProgramWithSource(ctx,1,&src,nullptr,&err);OK(err);
    if(clBuildProgram(prog,1,&gpu,"-cl-std=CL3.0",nullptr,nullptr)){
        char msg[8192]={};
        clGetProgramBuildInfo(prog,gpu,CL_PROGRAM_BUILD_LOG,sizeof(msg),msg,nullptr);
        fprintf(stderr,"%s\n",msg);return 2;
    }
    auto kernel=clCreateKernel(prog,"kernel_mul_mat_q4_0_f32",&err);OK(err);
    puts("k,local,max_width,subgroups,outputs,nmse,max_abs,us");
    std::mt19937 rng(123);
    for(int k:{32,2080}){
        const int m=67,n=3,batches=4;
        std::vector<Block>w(2*m*k/32);
        std::vector<float>x(n*k*batches+4),y(m*n*batches+8,99999),ref(m*n*batches);
        for(auto &r:w){ r.scale=(_Float16)((int(rng()%129)-64)/512.f);for(auto &v:r.q)v=rng()%256; }
        for(auto &v:x)v=(int(rng()%129)-64)/64.f;
        for(int z=0;z<batches;z++)for(int j=0;j<n;j++)for(int i=0;i<m;i++){
            double sum=0;
            for(int u=0;u<k;u++){
                auto &a=w[((z/2)*m+i)*(k/32)+u/32];
                int val=(a.q[u%16]>>(u%32<16?0:4))&15;
                sum+=(val-8)*(float)a.scale*x[4+(z*n+j)*k+u];
            }
            ref[(z*n+j)*m+i]=sum;
        }
        auto buf=[&](void *ptr,size_t len){
            auto r=clCreateBuffer(ctx,CL_MEM_READ_WRITE|CL_MEM_COPY_HOST_PTR,len,ptr,&err); OK(err); return r;
        };
        auto a=buf(w.data(),w.size()*18),b=buf(x.data(),x.size()*4),c=buf(y.data(),y.size()*4);
        unsigned idx=0;
        auto add=[&](auto arg){ OK(clSetKernelArg(kernel,idx++,sizeof(arg),&arg)); };
        add(a);add(cl_ulong(0));add(b);add(cl_ulong(16));add(c);add(cl_ulong(16));
        for(int v:{k,m,2,k,4,m,n,2,1})add(v);
        for(size_t wg:{16,32,64,96,128,256}){
            size_t width=0,count=0;
            OK(clGetKernelSubGroupInfo(kernel,gpu,CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE,sizeof(wg),&wg,sizeof(width),&width,nullptr));
            OK(clGetKernelSubGroupInfo(kernel,gpu,CL_KERNEL_SUB_GROUP_COUNT_FOR_NDRANGE,sizeof(wg),&wg,sizeof(count),&count,nullptr));
            if(!width || !count || count>groups || width*count<wg)return 4;
            size_t global[]={wg*((m+3)/4),n,batches},local[]={wg,1,1};
            float sentinel=99999;
            OK(clEnqueueFillBuffer(q,c,&sentinel,4,0,y.size()*4,0,nullptr,nullptr));
            auto launch=[&](){OK(clEnqueueNDRangeKernel(q,kernel,3,nullptr,global,local,0,nullptr,nullptr));};
            launch();
            OK(clEnqueueReadBuffer(q,c,CL_TRUE,0,y.size()*4,y.data(),0,nullptr,nullptr));
            double e=0,mag=0,mx=0;
            for(int u=0;u<4;u++)if(y[u]!=sentinel || y[y.size()-1-u]!=sentinel)return 5;
            for(size_t u=0;u<ref.size();u++){
                double d=y[4+u]-ref[u];e+=d*d;mag+=ref[u]*ref[u];mx=std::max(mx,std::abs(d));
            }
            if(!(e/mag<1e-9)){fprintf(stderr,"nmse %g\n",e/mag);return 6;}
            auto start=std::chrono::steady_clock::now();
            for(int it=0;it<8;it++)launch();
            OK(clFinish(q));
            printf("%d,%zu,%zu,%zu,%zu,%.8g,%.8g,%.2f\n",k,wg,width,count,ref.size(),e/mag,mx,
                std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count()/8);
        }
        for(auto mem:{a,b,c})OK(clReleaseMemObject(mem));
    }
    OK(clReleaseKernel(kernel));OK(clReleaseProgram(prog));OK(clReleaseCommandQueue(q));OK(clReleaseContext(ctx));
}
