#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <chrono>
#include <fstream>
#include <random>
#include <cstdio>
#include <vector>
#define OK(call) do { int rc=(call); if(rc){fprintf(stderr,"line %d error %d\n",__LINE__,rc);exit(2);} } while(0)
int main(){
    cl_platform_id platform;
    cl_device_id dev;
    OK(clGetPlatformIDs(1,&platform,nullptr));
    OK(clGetDeviceIDs(platform,CL_DEVICE_TYPE_GPU,1,&dev,nullptr));
    int err;
    auto ctx=clCreateContext(nullptr,1,&dev,nullptr,nullptr,&err);OK(err);
    auto q=clCreateCommandQueueWithProperties(ctx,dev,nullptr,&err);OK(err);
    std::ifstream f(".lab/rms-pack.cl");
    std::string code{std::istreambuf_iterator<char>(f),{}};
    auto src=code.c_str();
    auto p=clCreateProgramWithSource(ctx,1,&src,nullptr,&err);OK(err);
    if(clBuildProgram(p,1,&dev,"-cl-std=CL3.0",nullptr,nullptr)){
        char log[8192]={};
        clGetProgramBuildInfo(p,dev,CL_PROGRAM_BUILD_LOG,sizeof log,log,nullptr);
        fprintf(stderr,"%s\n",log);return 2;
    }
    auto kernel=[&](const char *name){auto k=clCreateKernel(p,name,&err);OK(err);return k;};
    auto rms=kernel("rms_only"), pack=kernel("lab_pack"), fused=kernel("rms_pack");
    std::mt19937 rng(121);
    std::uniform_real_distribution<float> rand(-2,2);
    puts("cols,width,bytes,changed,split_us,fused_us");
    for(int cols:{3,64})for(int blocks:{32,64,128}){
        int width=blocks*32;
        size_t size=cols*blocks*36;
        std::vector<float> x(cols*width),g(width);
        for(int i=width;i<cols*width;i++) x[i]=rand(rng);
        for(auto &a:g)a=rand(rng);
        auto buf=[&](size_t n,void *data=nullptr){
            auto b=clCreateBuffer(ctx,CL_MEM_READ_WRITE|(data?CL_MEM_COPY_HOST_PTR:0),n,data,&err);OK(err);return b;};
        auto in=buf(x.size()*4,x.data()),gain=buf(width*4,g.data()),mid=buf(x.size()*4),a=buf(size),b=buf(size);
        cl_ulong offset=0;
        auto args=[&](cl_kernel k,auto second,cl_mem first,cl_mem output){
            OK(clSetKernelArg(k,0,sizeof first,&first));
            OK(clSetKernelArg(k,1,sizeof second,&second));
            OK(clSetKernelArg(k,2,sizeof output,&output));
            OK(clSetKernelArg(k,3,sizeof cols,&cols));
            OK(clSetKernelArg(k,4,sizeof blocks,&blocks));
        };
        args(rms,gain,in,mid);args(pack,offset,mid,a);args(fused,gain,in,b);
        auto launch=[&](cl_kernel k){
            size_t local=blocks,global=cols*local;
            OK(clEnqueueNDRangeKernel(q,k,1,nullptr,&global,&local,0,nullptr,nullptr));
        };
        launch(rms);launch(pack);launch(fused);
        std::vector<unsigned char> left(size),right(size);
        OK(clEnqueueReadBuffer(q,a,CL_TRUE,0,size,left.data(),0,nullptr,nullptr));
        OK(clEnqueueReadBuffer(q,b,CL_TRUE,0,size,right.data(),0,nullptr,nullptr));
        size_t diff=0;
        for(size_t i=0;i<size;i++)diff+=left[i]!=right[i];
        if(diff){fprintf(stderr,"%zu differing bytes\n",diff);return 3;}
        using Clock=std::chrono::steady_clock;
        for(int r=0;r<6;r++){
            double us[2];
            for(int j=0;j<2;j++){
                int mode=j^(r%2);
                auto start=Clock::now();
                for(int i=0;i<12;i++){
                    if(mode)launch(fused);
                    else{launch(rms);launch(pack);}
                }
                OK(clFinish(q));
                us[mode]=std::chrono::duration<double,std::micro>(Clock::now()-start).count()/12;
            }
            printf("%d,%d,%zu,%zu,%.3f,%.3f\n",cols,width,size,diff,us[0],us[1]);
        }
        for(auto m:{in,gain,mid,a,b})OK(clReleaseMemObject(m));
    }
    for(auto k:{rms,pack,fused})OK(clReleaseKernel(k));
    OK(clReleaseProgram(p));OK(clReleaseCommandQueue(q));OK(clReleaseContext(ctx));
}
