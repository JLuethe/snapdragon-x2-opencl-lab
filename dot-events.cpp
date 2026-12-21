#define CL_TARGET_OPENCL_VERSION 300
#include <CL/cl.h>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>
#define CHECK(x) do { int rc=(x); if(rc){fprintf(stderr,"line %d rc %d\n",__LINE__,rc);return 1;} }while(0)
int main(){
    cl_platform_id platform;
    cl_device_id dev;
    CHECK(clGetPlatformIDs(1,&platform,nullptr));
    CHECK(clGetDeviceIDs(platform,CL_DEVICE_TYPE_GPU,1,&dev,nullptr));
    int err;
    auto ctx=clCreateContext(nullptr,1,&dev,nullptr,nullptr,&err);
    CHECK(err);
    cl_queue_properties props[]={CL_QUEUE_PROPERTIES,CL_QUEUE_PROFILING_ENABLE,0};
    auto q=clCreateCommandQueueWithProperties(ctx,dev,props,&err);
    CHECK(err);
    const char *src=R"(
    kernel void accumulate(global const char4 *a,global const char4 *b,global int *dst,int packed){
        int i=get_global_id(0);
        int acc=0;
        for(int k=0;k<32;k++){
            char4 x=a[i],y=b[(i+4096*k)&65535];
            acc+=packed?dot_4x8packed_ss_int(as_uint(x),as_uint(y)):dot(x,y);
        }
        dst[i]+=acc;
    })";
    auto prog=clCreateProgramWithSource(ctx,1,&src,nullptr,&err);CHECK(err);
    CHECK(clBuildProgram(prog,1,&dev,"-cl-std=CL3.0",nullptr,nullptr));
    auto kernel=clCreateKernel(prog,"accumulate",&err);CHECK(err);
    const size_t n=65536;
    std::vector<int8_t>a(4*n),b(4*n);
    std::vector<int>oracle(n),out(n);
    std::mt19937 rng(82);
    for(auto *v:{&a,&b})for(auto &x:*v)x=int(rng()%256)-128;
    for(size_t i=0;i<n;i++)for(int k=0;k<32;k++)for(int j=0;j<4;j++)
        oracle[i]+=a[i*4+j]*b[((i+4096*k)&65535)*4+j];
    cl_mem buffers[3];
    for(int i=0;i<3;i++){
        buffers[i]=clCreateBuffer(ctx,i==2?CL_MEM_READ_WRITE:CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR,
            4*n,i==2?nullptr:i==0?a.data():b.data(),&err);CHECK(err);
        CHECK(clSetKernelArg(kernel,i,sizeof(cl_mem),buffers+i));
    }
    puts("round,packed,events,commands,wall_us,kernel_us,mismatches");
    for(int r=0;r<=6;r++)for(int k=0;k<4;k++){
        int mode=r%2?3-k:k;
        int packed=mode/2,events=mode%2,zero=0,count=r?12:1;
        CHECK(clSetKernelArg(kernel,3,4,&packed));
        CHECK(clEnqueueFillBuffer(q,buffers[2],&zero,4,0,4*n,0,nullptr,nullptr));
        CHECK(clFinish(q));
        cl_event chain[12];
        auto start=std::chrono::steady_clock::now();
        for(int i=0;i<count;i++){
            bool wait=events && i>0;
            CHECK(clEnqueueNDRangeKernel(q,kernel,1,nullptr,&n,nullptr,wait?1:0,wait?chain+i-1:nullptr,chain+i));
            if(!events)CHECK(clFinish(q));
        }
        if(events)CHECK(clWaitForEvents(1,chain+count-1));
        double wall=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
        cl_ulong elapsed=0;
        for(int i=0;i<count;i++){
            cl_ulong begin,end;
            CHECK(clGetEventProfilingInfo(chain[i],CL_PROFILING_COMMAND_START,sizeof begin,&begin,nullptr));
            CHECK(clGetEventProfilingInfo(chain[i],CL_PROFILING_COMMAND_END,sizeof end,&end,nullptr));
            if(end<begin)return 2;
            elapsed+=end-begin;
            CHECK(clReleaseEvent(chain[i]));
        }
        CHECK(clEnqueueReadBuffer(q,buffers[2],CL_TRUE,0,4*n,out.data(),0,nullptr,nullptr));
        int bad=0;
        for(size_t i=0;i<n;i++)bad+=out[i]!=count*oracle[i];
        printf("%d,%d,%d,%d,%.3f,%.3f,%d\n",r,packed,events,count,wall,elapsed/1000.,bad);
        if(bad)return 3;
    }
    for(auto b:buffers)CHECK(clReleaseMemObject(b));
    CHECK(clReleaseKernel(kernel));CHECK(clReleaseProgram(prog));
    CHECK(clReleaseCommandQueue(q));CHECK(clReleaseContext(ctx));
}
