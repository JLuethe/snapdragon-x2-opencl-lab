"""Test FP32 accumulation selectively. Only adjust eligible matrix ops on the device context."""
from pathlib import Path
s=Path('handoff.cpp').read_text().replace('prompt(512)','prompt(64)')
needle='        ctx = llama_init_from_model(model, c);'
assert s.count(needle)==1
s=s.replace(needle,'''        if(dev && std::getenv("X2_FP32_LAYERS")) {
            c.cb_eval=[](ggml_tensor *t,bool ask,void *) -> bool {
                if(ask && t->op==GGML_OP_MUL_MAT){
                    int layer=-1;
                    if(sscanf(t->src[0]->name,"blk.%d.",&layer)==1 && layer>=0 &&
                       layer<std::atoi(std::getenv("X2_FP32_LAYERS"))){
                        check(ggml_prec_set_acc(t,GGML_PREC_F32));
                        static int seen=0;
                        if(seen++<7)fprintf(stderr,"FP32_ACC %s\\n",t->src[0]->name);
                    }
                }
                return false;
            };
        }
''' +needle)
Path('.lab/vk-precision/control.cpp').write_text(s)
