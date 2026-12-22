// Deterministic, untrained two-block GGUF. Never reads downloaded weights.
#include "llama.h"
#include "gguf.h"
#include <cassert>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
extern "C" void quantize_row_iq4_nl_ref(const float*,void*,int64_t);
static void create(const char *file){
    auto ctx=ggml_init({64<<20,nullptr,false});
    auto g=gguf_init_empty();
    gguf_set_val_str(g,"general.architecture","llama");
    gguf_set_val_u32(g,"llama.context_length",128);
    gguf_set_val_u32(g,"llama.embedding_length",768);
    gguf_set_val_u32(g,"llama.attention.head_count",12);
    gguf_set_val_u32(g,"llama.block_count",2);
    gguf_set_val_u32(g,"llama.feed_forward_length",1536);
    gguf_set_val_f32(g,"llama.attention.layer_norm_rms_epsilon",1e-5f);
    gguf_set_val_u32(g,"llama.vocab_size",256);
    gguf_set_val_str(g,"tokenizer.ggml.model","none");
    std::mt19937 rng(226);
    auto add=[&](std::string name,int k,int m=1){
        bool iq=name.find("ffn_down")!=std::string::npos;
        auto w=ggml_new_tensor_2d(ctx,iq?GGML_TYPE_IQ4_NL:GGML_TYPE_F32,k,m);
        ggml_set_name(w,(name+".weight").c_str());
        if(m==1)std::fill_n(static_cast<float*>(w->data),k,1.f);
        else{
            std::vector<float> data(k*m);
            for(auto &v:data)v=(int(rng()%2049)-1024)/16384.f;
            if(!iq)std::copy_n(data.data(),k*m,static_cast<float*>(w->data));
            else quantize_row_iq4_nl_ref(data.data(),w->data,k*m);
        }
        gguf_add_tensor(g,w);
    };
    add("token_embd",768,256);add("output_norm",768);add("output",768,256);
    for(int i=0;i<2;i++){
        std::string p="blk."+std::to_string(i)+".";
        add(p+"attn_norm",768);add(p+"ffn_norm",768);
        for(auto suffix:{"attn_q","attn_k","attn_v","attn_output"})add(p+suffix,768,768);
        for(auto suffix:{"ffn_up","ffn_gate"})add(p+suffix,768,1536);
        add(p+"ffn_down",1536,768);
    }
    assert(gguf_write_to_file(g,file,false));
    gguf_free(g);ggml_free(ctx);
}
int main(int argc,char **argv){
    assert(argc==3);
    std::string mode=argv[2];
    llama_backend_init();
    if(mode=="create"){
        create(argv[1]);
        llama_backend_free();
        return 0;
    }
    assert(mode=="stock" || mode=="sme");
    auto p=llama_model_default_params();
    p.n_gpu_layers=0;
    p.use_extra_bufts=mode=="stock" || getenv("X2_NL_NATIVE");
    auto model=llama_model_load_from_file(argv[1],p);
    assert(model);
    auto c=llama_context_default_params();
    c.n_ctx=256;c.n_threads=c.n_threads_batch=3;
    const bool generate=getenv("X2_GENERATE");
    for(int n:{64,96}){
        auto ctx=llama_init_from_model(model,c);
        assert(ctx);
        auto b=llama_batch_ext_init(ctx);
        int next=0;
        for(int step=0;step<(generate?129:12);step++){
            const int len=generate && step ? 1 : n;
            if(!generate || !step)llama_memory_clear(llama_get_memory(ctx),true);
            llama_batch_ext_clear(b);
            for(int i=0;i<len;i++){
                llama_pos pos=len==1?n+step-1:i;
                assert(llama_batch_ext_add_token(b,0,len==1?next:(i*7+step*17+3)%256)==i);
                assert(llama_batch_ext_set_pos(b,i,&pos));
                assert(llama_batch_ext_set_output_logits(b,i,true));
            }
            auto start=std::chrono::steady_clock::now();
            assert(llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,b)==0);
            auto scores=llama_get_logits(ctx);
            assert(scores);
            auto us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
            fprintf(stderr,"sample,%d,%d,%.3f\n",n,step,us);
            for(int i=0;i<256*len;i++)assert(std::isfinite(scores[i]));
            const float *last=scores+(len-1)*256;
            next=std::max_element(last,last+256)-last;
            if(generate)fprintf(stderr,"next,%d,%d,%d\n",n,step,next);
            assert(fwrite(scores,sizeof(float),len*256,stdout)==size_t(len*256));
        }
        llama_batch_ext_free(b);
        llama_free(ctx);
    }
    llama_model_free(model);
    llama_backend_free();
}
