// Compile after the run helpers from handoff.cpp. A fresh context pair per policy.
static unsigned mask;
static std::string scope;
static unsigned seen;
static bool precision(ggml_tensor *t,bool ask,void *){
    if(!ask || t->op!=GGML_OP_MUL_MAT)return false;
    int layer=-1;
    const std::string name=t->src[0]->name;
    if(sscanf(name.c_str(),"blk.%d.",&layer)!=1 || layer<0 || layer>=32)return false;
    if(!(mask&(1u<<layer)))return false;
    if(scope=="attn" && name.find(".attn_")==std::string::npos)return false;
    if(scope=="ffn" && name.find(".ffn_")==std::string::npos)return false;
    check(ggml_prec_set_acc(t,GGML_PREC_F32));
    seen|=1u<<layer;
    return false;
}
static std::vector<int> complete(run &cpu,std::vector<float> scores,int pos,int steps){
    std::vector<int> ids;
    for(int j=0;j<steps;j++){
        int token=top(scores);
        ids.push_back(token);
        if(llama_vocab_is_eog(llama_model_get_vocab(cpu.model),token))break;
        if(j+1<steps)scores=cpu.eval({token},pos+j);
    }
    return ids;
}
int main(int argc,char **argv){
    check(argc==7);
    ggml_backend_load_all();
    llama_backend_init();
    auto dev=ggml_backend_dev_by_name("Vulkan0");check(dev);
    scope=argv[3];
    check(scope=="attn" || scope=="ffn" || scope=="all");
    mask=std::stoul(argv[4],nullptr,0);
    const int steps=std::stoi(argv[5]),limit=std::stoi(argv[6]);
    check(steps>=0 && steps<=64 && limit>=1 && limit<=100);
    {
        run cpu(argv[1],nullptr),gpu(argv[1],dev);
        std::ifstream file(argv[2]);check(file.good());
        puts("id,n,mask,seen,scope,pp_nmse,next_nmse,pp_match,next_match,cpu_ms,gpu_ms,transfer_ms,generated,common_prefix,exact");
        for(int index=0;index<limit;index++){
            std::string prompt;
            check(bool(std::getline(file,prompt)));
            std::vector<int> ids(128);
            int n=0;
            if(prompt.rfind("IDS ",0)==0){
                std::istringstream stream(prompt.substr(4));
                int id;
                while(stream>>id){check(n<128 && id>=0 && id<cpu.vocab);ids[n++]=id;}
            }else n=llama_tokenize(llama_model_get_vocab(cpu.model),prompt.data(),prompt.size(),ids.data(),128,true,false);
            check(n>1 && n<=128);
            ids.resize(n);
            cpu.clear();gpu.clear();
            auto t=clock_type::now();
            auto ref=cpu.eval(ids,0);
            double host=elapsed(t);
            auto save=[](run &r){
                std::vector<uint8_t> data(llama_state_seq_get_size(r.ctx,0));
                check(!data.empty() && llama_state_seq_get_data(r.ctx,data.data(),data.size(),0)==data.size());
                return data;
            };
            const bool audit=std::getenv("LAB_VERIFY_RESTORE")!=nullptr;
            auto positions=[&](run &r,int length){
                auto mem=llama_get_memory(r.ctx);
                check(llama_memory_seq_pos_min(mem,0)==0);
                check(llama_memory_seq_pos_max(mem,0)==length-1);
            };
            auto restore=[&](const std::vector<uint8_t>&data){
                cpu.clear();
                check(llama_state_seq_set_data(cpu.ctx,data.data(),data.size(),0)==data.size());
                if(audit)positions(cpu,n);
            };
            auto base=(steps||audit)?save(cpu):std::vector<uint8_t>{};
            auto next=cpu.eval({top(ref)},n);
            t=clock_type::now();
            auto other=gpu.eval(ids,0);
            double device=elapsed(t);
            check(!mask || seen);
            t=clock_type::now();
            auto state=save(gpu);
            restore(state);
            double transfer=elapsed(t);
            auto follow=cpu.eval({top(ref)},n);
            if(audit){
                positions(cpu,n+1);
                positions(gpu,n);
                restore(base);
                check(cpu.eval({top(ref)},n)==next);
                restore(state);
                check(cpu.eval({top(ref)},n)==follow);
                auto margin=[](const std::vector<float>& v){
                    const int first=top(v);
                    float second=-INFINITY;
                    for(int j=0;j<(int)v.size();j++)if(j!=first)second=std::max(second,v[j]);
                    return v[first]-second;
                };
                fprintf(stderr,"restore,%d,%.9g,%.9g,%.9g,%.9g\n",index,margin(ref),margin(other),margin(next),margin(follow));
            }
            int count=0,prefix=0,exact=-1;
            if(steps){
                restore(base);
                auto a=complete(cpu,ref,n,steps);
                restore(state);
                auto b=complete(cpu,other,n,steps);
                count=a.size();
                while(prefix<count && prefix<(int)b.size() && a[prefix]==b[prefix])prefix++;
                exact=a==b;
            }
            printf("%d,%d,%u,%u,%s,%.10g,%.10g,%d,%d,%.4f,%.4f,%.4f,%d,%d,%d\n",index,n,mask,seen,scope.c_str(),
                   nmse(ref,other),nmse(next,follow),top(ref)==top(other),top(next)==top(follow),host,device,transfer,count,prefix,exact);
            fflush(stdout);
            usleep(120000);
        }
    }
    llama_backend_free();
}
