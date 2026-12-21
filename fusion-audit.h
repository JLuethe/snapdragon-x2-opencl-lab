    if (getenv("X2_AUDIT_QKV")) {
        static thread_local unsigned epoch=0;
        ++epoch;
        static thread_local const ggml_tensor *last_q=nullptr;
        static thread_local unsigned q_epoch=0;
        static thread_local int q_layer=-1;
        for (int i=0;i<cgraph->n_nodes;++i) {
            const auto *mm=cgraph->nodes[i];
            if (mm->op!=GGML_OP_MUL_MAT || !mm->src[1] || !mm->src[0]) continue;
            const auto *input=mm->src[1];
            if (input->ne[1]<32) continue;
            const char *name=mm->src[0]->name;
            if (!strstr(name,"attn_q.weight") && !strstr(name,"attn_k.weight") && !strstr(name,"attn_v.weight")) continue;
            int producer=-1;
            for(int p=0;p<i;p++) if(cgraph->nodes[p]==input) producer=p;
            bool norm=input->op==GGML_OP_MUL && input->src[0] && input->src[1] &&
                (input->src[0]->op==GGML_OP_RMS_NORM || input->src[1]->op==GGML_OP_RMS_NORM);
            int layer=-1;
            if(sscanf(name,"blk.%d.",&layer)!=1) continue;
            if(strstr(name,"attn_q.weight")) {
                last_q=input;
                q_layer=layer;
                q_epoch=epoch;
            }
            bool same=layer==q_layer && epoch-q_epoch<=1 && last_q==input;
            fprintf(stderr,"qkv,%u,%d,%s,%s,%d,%s,%d,%ld,%ld,%d\n",epoch,i,name,
                ggml_type_name(mm->src[0]->type),producer,ggml_op_name(input->op),
                (int)norm,(long)input->ne[0],(long)input->ne[1],(int)same);
        }
    }
