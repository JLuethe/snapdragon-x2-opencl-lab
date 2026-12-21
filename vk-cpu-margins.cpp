#include <sstream>
// Compile after the CPU run helper in handoff.cpp. No backend plugin discovery.
static float gap(const std::vector<float> &v) {
    const int first=top(v);
    float second=-INFINITY;
    for(int i=0;i<int(v.size());++i) {
        check(std::isfinite(v[i]));
        if(i!=first)second=std::max(second,v[i]);
    }
    return v[first]-second;
}
int main(int argc,char **argv) {
    check(argc==5 && getenv("LAB_SHORT_CONTROL"));
    const int lo=std::stoi(argv[3]),hi=std::stoi(argv[4]);
    check(0<=lo && lo<hi && hi<=100);
    llama_backend_init();
    for(size_t i=0;i<ggml_backend_dev_count();i++)
        check(ggml_backend_dev_type(ggml_backend_dev_get(i))==GGML_BACKEND_DEVICE_TYPE_CPU);
    {
        run cpu(argv[1],nullptr);
        std::ifstream file(argv[2]);check(file.good());
        puts("id,n,cpu_prompt,cpu_next");
        for(int i=0;i<hi;i++) {
            std::string prompt;
            check(bool(std::getline(file,prompt)));
            if(i<lo)continue;
            std::vector<int> ids(128);
            int n=0;
            if(prompt.rfind("IDS ",0)==0){
                std::istringstream stream(prompt.substr(4));
                int id;
                while(stream>>id){check(n<128 && id>=0 && id<cpu.vocab);ids[n++]=id;}
                check(stream.eof());
            }else n=llama_tokenize(llama_model_get_vocab(cpu.model),prompt.data(),prompt.size(),ids.data(),128,true,false);
            check(n>1 && n<=128);
            ids.resize(n);
            cpu.clear();
            auto ref=cpu.eval(ids,0);
            auto next=cpu.eval({top(ref)},n);
            printf("%d,%d,%.9g,%.9g\n",i,n,gap(ref),gap(next));
            fflush(stdout);
        }
    }
    llama_backend_free();
}
