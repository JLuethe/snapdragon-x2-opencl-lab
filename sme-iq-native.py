"""Private repack module. Preserve stock storage, conversion, scheduler and decode fallback."""
from pathlib import Path
import json,os,shlex,subprocess,sys

root=Path(os.environ['V1'])
src=root/'llama.cpp'
path='ggml/src/ggml-cpu/repack.cpp'
pin='59b716523f1ba73be12a9f0f51eb4c072b7fa523'
d=Path(sys.argv[1]).resolve()
unit=src/path
s=subprocess.check_output(['git','-C',src,'show',pin+':'+path],text=True)
if unit.read_text()!=s or subprocess.check_output(['git','-C',src,'rev-parse','HEAD'],text=True).strip()!=pin:
    raise ValueError('unexpected revision')
mark='        ggml_barrier(params->threadpool);'
pos=s.index(mark,s.index('    void forward_mul_mat('))+len(mark)
s=s[:pos]+'''
        if (INTER_SIZE == 4 && NB_COLS == 4 && PARAM_TYPE == GGML_TYPE_Q8_0 &&
            src0->type == GGML_TYPE_IQ4_NL && src1->type == GGML_TYPE_F32 &&
            dst->type == GGML_TYPE_F32 && !params->use_ref && nth == 3 &&
            ne01 == 768 && (ne00 == 1536 || ne00 == 2048 || ne00 == 4096) &&
            (ne11 == 64 || ne11 == 96) && ne12 == 1 && ggml_is_contiguous(src0) &&
            ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
            getenv("X2_SME_PANEL") && x2_available()) {
            if (!ith && getenv("X2_SME_TRACE")) fprintf(stderr,"native_nl %ld %ld %ld\\n",(long)ne01,(long)ne11,(long)ne00);
            x2_native((const unsigned char *)src0->data,(const unsigned char *)wdata,
                      (float *)dst->data,ne01,ne11,ne00,ith,nth);
            return;
        }
'''+s[pos:]
s='''extern "C" int x2_available(void);
extern "C" void x2_native(const unsigned char *,const unsigned char *,float *,int,int,int,int,int);
'''+s
copy=d/'repack.cpp'
copy.write_text(s)
entry,=[e for e in json.loads((root/'build/compile_commands.json').read_text()) if Path(e['file'])==unit]
cwd=Path(entry['directory'])
cc=shlex.split(entry['command'])
obj=cc[cc.index('-o')+1]
cc[cc.index('-o')+1]=str(d/'repack.o')
cc[cc.index(str(unit))]=str(copy)
subprocess.run(cc+['-I'+str(unit.parent)],cwd=cwd,check=True)
ld=shlex.split((cwd/'CMakeFiles/ggml-cpu.dir/link.txt').read_text())
ld[ld.index(obj)]=str(d/'repack.o')
ld[ld.index('-o')+1]=str(d/'libggml-cpu.so.1')
subprocess.run([a for a in ld if not a.startswith('-Wl,--dependency-file=')]+[str(d/'panel.o')],cwd=cwd,check=True)
