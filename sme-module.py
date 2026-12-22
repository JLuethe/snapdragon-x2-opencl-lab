"""Link an isolated CPU library against pinned b12973 build inputs."""
from pathlib import Path
import json
import os
import shlex
import subprocess
root=Path(os.environ['V1'])
src=root/'llama.cpp'
out=Path(os.environ.get('PANEL_DIR','.lab/panel')).resolve()
out.mkdir(exist_ok=True)
pin=subprocess.check_output(['git','rev-parse','HEAD'],cwd=src,text=True).strip()
if pin!='59b716523f1ba73be12a9f0f51eb4c072b7fa523':
    raise ValueError(pin)
unit=src/'ggml/src/ggml-cpu/ggml-cpu.c'
entry,=[r for r in json.loads((root/'build/compile_commands.json').read_text()) if Path(r['file'])==unit]
cwd=Path(entry['directory'])
text=unit.read_text()
i=text.index('void ggml_compute_forward_mul_mat(')
j=text.index('// ggml_compute_forward_mul_mat_id',i)
part=text[i:j]
needle='    if (ggml_compute_forward_mul_mat_tiled(params, dst)) {'
part=part.replace(needle,'''    extern int x2_available(void);
    extern void x2_panel(int,const unsigned char*,const unsigned char*,float*,int,int,int,int,int);
    const bool panel = !params->use_ref && getenv("X2_SME_PANEL") &&
        (src0->type==GGML_TYPE_Q4_0 || src0->type==GGML_TYPE_Q8_0 || src0->type==GGML_TYPE_IQ4_NL) &&
        src1->type==GGML_TYPE_F32 && dst->type==GGML_TYPE_F32 && !ggml_is_transposed(src0) &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
        ggml_is_matrix(src0) && ggml_is_matrix(src1) && ggml_is_matrix(dst) &&
        !(src0->ne[0]%32) && !(src0->ne[1]%32) && !(src1->ne[1]%32) && x2_available();
    if (!panel && ggml_compute_forward_mul_mat_tiled(params, dst)) {''')
part=part.replace('if (!params->use_ref && src1_cont)', 'if (!panel && !params->use_ref && src1_cont)')
key='    ggml_barrier(params->threadpool);\n\n#if GGML_USE_LLAMAFILE'
assert part.count(key)==1 and 'const bool panel' in part
part=part.replace(key,'''    ggml_barrier(params->threadpool);
    if (panel) {
        GGML_ASSERT(vec_dot_type==GGML_TYPE_Q8_0);
        if(!ith) {
            static int reported=0;
            if(!reported++) fprintf(stderr,"x2_panel %d %ld %ld %ld\\n",src0->type,(long)ne01,(long)ne11,(long)ne00);
        }
        x2_panel(src0->type,src0->data,params->wdata,dst->data,ne01,ne11,ne00,ith,nth);
        ggml_compute_forward_mul_mat_scale(params,dst);
        return;
    }

#if GGML_USE_LLAMAFILE''')
if os.getenv('X2_BANK_MODULE'):
    part=part.replace('src0->type==GGML_TYPE_Q4_0 || src0->type==GGML_TYPE_Q8_0 || src0->type==GGML_TYPE_IQ4_NL',
        'src0->type==GGML_TYPE_Q4_K || src0->type==GGML_TYPE_Q5_K || src0->type==GGML_TYPE_Q6_K')
    part=part.replace('!(src0->ne[0]%32)', 'src0->ne[0]>0 && src0->ne[0]<=4096 && src0->ne[1]<=65536 && src1->ne[1]<=4096 && !(src0->ne[0]%256)')
    part=part.replace('vec_dot_type==GGML_TYPE_Q8_0','vec_dot_type==GGML_TYPE_Q8_K')
    part=part.replace('x2_panel(', 'x2_bank_panel(')
    part=part.replace('static int reported=0;', '').replace('if(!reported++)', 'if(getenv("X2_SME_TRACE"))')
    part=part.replace('extern int x2_available(void);','extern int x2_available(void); extern int x2_bank_vl(void);')
    part=part.replace('&& x2_available();', '&& x2_available() && x2_bank_vl() && src0->ne[1]==96 && (params->nth==1 || params->nth==3);')
    if os.getenv('X2_BANK_WIDE'):
        part=part.replace('src0->ne[1]==96 && (params->nth==1 || params->nth==3)',
                          '(src0->ne[1]==1024 || src0->ne[1]==4096) && params->nth==4 && src0->ne[0]==4096 && (src1->ne[1]==64 || src1->ne[1]==96)')
    if os.getenv('X2_FUSED_TILE'):
        part=part.replace('!(src1->ne[1]%32)', 'src1->ne[1]>0 && src1->ne[1]<=96 && !(src1->ne[1]%4)')
        part=part.replace('src0->ne[1]==96 && (params->nth==1 || params->nth==3)', 'src0->ne[1]>=128 && params->nth==4')
        part=part.replace('if (src1->type != vec_dot_type) {', 'if (!panel && src1->type != vec_dot_type) {')
        part=part.replace('src0->data,params->wdata,dst->data','src0->data,src1->data,dst->data')
        assert 'src0->data,src1->data,dst->data' in part
    elif os.getenv('X2_DIRECT_INPUT'):
        mark='    if (src1->type != vec_dot_type) {'
        assert part.count(mark)==1
        part=part.replace(mark,'''    if (panel) {
        extern void x2_direct_input(const float *,void *,int,int,int,int);
        GGML_ASSERT(params->wsize >= (size_t)ne11*(ne10/256)*292);
        x2_direct_input(src1->data,params->wdata,ne11,ne10,ith,nth);
    } else if (src1->type != vec_dot_type) {''')
    if os.getenv('X2_BANK_SELECT'):
        import csv
        keys=[]
        with open('results/bank-training.csv') as f:
            for r in csv.DictReader(f):
                if int(r['wins'])!=6 or float(r['median_ratio'])<=1.05:
                    continue
                fmt={'q4_K':'GGML_TYPE_Q4_K','q5_K':'GGML_TYPE_Q5_K','q6_K':'GGML_TYPE_Q6_K'}[r['format']]
                t,m,k,n=(int(r[x]) for x in ('threads','m','k','n'))
                keys.append(f'(src0->type=={fmt} && params->nth=={t} && src0->ne[1]=={m} && src0->ne[0]=={k} && src1->ne[1]=={n})')
        if len(set(keys))!=27:
            raise ValueError('unexpected training table')
        part=part.replace('&& x2_available()', '&& ('+' || '.join(keys)+') && x2_available()')
    assert 'x2_bank_vl()' in part
    assert 'GGML_TYPE_Q5_K' in part and 'x2_bank_panel(src0->type,' in part
elif os.getenv('X2_IQ_MODULE'):
    if os.getenv('X2_K_MODULE'):
        raise ValueError("choose one module")
    part=part.replace('src0->type==GGML_TYPE_Q4_0 || src0->type==GGML_TYPE_Q8_0 || src0->type==GGML_TYPE_IQ4_NL',
        'src0->type==GGML_TYPE_IQ4_XS || src0->type==GGML_TYPE_IQ4_NL')
    part=part.replace('!(src0->ne[0]%32)', 'src0->ne[0]<=16384 && src0->ne[1]<=65536 && src1->ne[1]<=4096 && !(src0->ne[0]%256)')
    part=part.replace('vec_dot_type==GGML_TYPE_Q8_0','vec_dot_type==(src0->type==GGML_TYPE_IQ4_XS?GGML_TYPE_Q8_K:GGML_TYPE_Q8_0)')
    part=part.replace('x2_panel(', 'x2_iq_panel(').replace('x2_iq_panel(src0->type,','x2_iq_panel(src0->type==GGML_TYPE_IQ4_XS,')
    part=part.replace('static int reported=0;', '').replace('if(!reported++)', 'if(getenv("X2_SME_TRACE"))')
    if os.getenv('X2_NL_REPACK_ORDER'):
        assert part.count('!(src1->ne[1]%32)')==1
        part=part.replace('!(src1->ne[1]%32)', '''src0->type==GGML_TYPE_IQ4_NL && src0->ne[0]>0 && src0->ne[1]>0 &&
            (src1->ne[1]==1 || (src1->ne[1]>=64 && !(src1->ne[1]%32) &&
            src0->ne[0]<=4096 && (src0->ne[1]/32)%params->nth==0 && getenv("X2_IQ_REUSE")))''')
    assert 'x2_iq_panel(src0->type==' in part and '!(src0->ne[0]%256)' in part
elif os.getenv('X2_K_MODULE'):
    part=part.replace('src0->type==GGML_TYPE_Q4_0 || src0->type==GGML_TYPE_Q8_0 || src0->type==GGML_TYPE_IQ4_NL',
        'src0->type==GGML_TYPE_Q4_K || src0->type==GGML_TYPE_IQ4_XS')
    part=part.replace('src0->ne[0]%32','src0->ne[0]%256').replace('vec_dot_type==GGML_TYPE_Q8_0','vec_dot_type==GGML_TYPE_Q8_K')
    part=part.replace('x2_panel(', 'x2_k_panel(')
    assert 'GGML_TYPE_IQ4_XS' in part and 'vec_dot_type==GGML_TYPE_Q8_K' in part
copy=out/'ggml-cpu.c'
copy.write_text(text[:i]+part+text[j:])
cc=shlex.split(entry['command'])
obj=cc[cc.index('-o')+1]
cc[cc.index('-o')+1]=str(out/'panel-cpu.o')
cc[cc.index(str(unit))]=str(copy)
subprocess.run(cc,cwd=cwd,check=True)
ld=shlex.split((cwd/'CMakeFiles/ggml-cpu.dir/link.txt').read_text())
ld[ld.index(obj)]=str(out/'panel-cpu.o')
ld[ld.index('-o')+1]=str(out/'libggml-cpu.so.1')
ld=[arg for arg in ld if not arg.startswith('-Wl,--dependency-file=')]
subprocess.run(ld+[str(out/'panel.o')],cwd=cwd,check=True)
