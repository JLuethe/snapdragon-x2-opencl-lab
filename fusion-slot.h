static pack_span x2_span(const ggml_tensor *t){
    if(!t || t->type!=GGML_TYPE_F32 || !t->extra || !ggml_is_contiguous(t))return {};
    const auto *e=static_cast<const ggml_tensor_extra_cl *>(t->extra);
    if(e->offset>UINT64_MAX-t->view_offs)return {};
    return {e->data_device,e->offset+t->view_offs,ggml_nbytes(t)};
}
static pack_key x2_key(const ggml_tensor *t){
    return {t,x2_span(t),t->ne[0],t->ne[1]};
}
// Single in-order queue, up to three adjacent projections. Keep the float output for other consumers.
struct fused_pack_state {
    cl_kernel kernel=nullptr;
    cl_mem buffer=nullptr;
    cl_command_queue queue=nullptr;
    const ggml_tensor *consumer=nullptr;
    const ggml_tensor *activation=nullptr;
    size_t capacity=0;
    pack_key key{};
    int uses=0;
    void clear(){
        key={};
        activation=consumer=nullptr;
        uses=0;
    }
    void release(){
        if(buffer) clReleaseMemObject(buffer);
        buffer=nullptr;
        capacity=0;
    }
    ~fused_pack_state(){
        release();
        if(kernel) clReleaseKernel(kernel);
        if(queue) clReleaseCommandQueue(queue);
    }
};
static thread_local fused_pack_state fp_state;
static bool fuse_projection(ggml_backend_opencl_context *ctx,ggml_tensor *rms,ggml_tensor *mul,ggml_tensor *mm){
    if(!getenv("X2_FUSE_PACK") || mm->op!=GGML_OP_MUL_MAT || mm->src[1]!=mul ||
       mm->src[0]->type!=GGML_TYPE_Q4_0 || !ggml_is_matrix(mm->src[0])) return false;
    auto x=rms->src[0];
    auto g=mul->src[0]==rms ? mul->src[1] : mul->src[0];
    int cols=x->ne[1],blocks=64;
    if(x->ne[0]!=2048 || cols<32 || cols>512 || !ggml_is_matrix(x) ||
       !ggml_are_same_shape(x,mul) || ggml_nelements(g)!=2048 ||
       !ggml_is_contiguous(x) || !ggml_is_contiguous(g) || !ggml_is_contiguous(mul)) return false;
    auto key=x2_key(mul);
    if(!key.allows(key,x2_span(mm),false) || !key.span.disjoint(x2_span(x)) ||
       !key.span.disjoint(x2_span(g)) || mm->src[0]->ne[0]!=2048) return false;
    auto &s=fp_state;
    if(s.queue && s.queue!=ctx->queue) return false;
    if(!s.kernel){
        cl_command_queue_properties props=0;
        CL_CHECK(clGetCommandQueueInfo(ctx->queue,CL_QUEUE_PROPERTIES,sizeof(props),&props,nullptr));
        if(props & CL_QUEUE_OUT_OF_ORDER_EXEC_MODE_ENABLE) return false;
        const char *src=R"X2CLC(
LAB_SOURCE
)X2CLC";
        cl_int rc;
        cl_program p=clCreateProgramWithSource(ctx->context,1,&src,nullptr,&rc);
        CL_CHECK(rc);
        CL_CHECK(clBuildProgram(p,0,nullptr,"-cl-std=CL3.0",nullptr,nullptr));
        s.kernel=clCreateKernel(p,"rms_pack",&rc);
        CL_CHECK(rc);
        CL_CHECK(clReleaseProgram(p));
        CL_CHECK(clRetainCommandQueue(ctx->queue));
        s.queue=ctx->queue;
    }
    s.clear();
    cl_int rc;
    size_t bytes=(size_t)cols*blocks*36;
    if(s.capacity<bytes){
        s.release();
        s.buffer=clCreateBuffer(ctx->context,CL_MEM_READ_WRITE,bytes,nullptr,&rc);
        CL_CHECK(rc);
        s.capacity=bytes;
    }
    s.key=key;
    s.activation=mul;
    auto arg=[&](int i,auto value){CL_CHECK(clSetKernelArg(s.kernel,i,sizeof(value),&value));};
    auto tensor=[&](int i,int j,ggml_tensor *t){
        auto extra=(ggml_tensor_extra_cl *)t->extra;
        arg(i,extra->data_device);
        arg(j,cl_ulong(extra->offset+t->view_offs));
    };
    tensor(0,5,x); tensor(1,6,g); tensor(7,8,mul);
    arg(2,s.buffer);arg(3,cols);arg(4,blocks);
    float eps;
    memcpy(&eps,rms->op_params,sizeof(float));
    arg(9,eps);
    size_t local=64,global=local*cols;
    CL_CHECK(clEnqueueNDRangeKernel(ctx->queue,s.kernel,1,nullptr,&global,&local,0,nullptr,nullptr));
    s.consumer=mm;
    return true;
}
