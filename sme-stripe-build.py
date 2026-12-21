"""Link an isolated CPU library against pinned b12973 build inputs."""
from pathlib import Path
import json
import os
import shlex
import subprocess
root=Path(os.environ['V1'])
src=root/'llama.cpp'
import sys
out=Path(sys.argv[1]).resolve()
out.mkdir()
pin=subprocess.check_output(['git','rev-parse','HEAD'],cwd=src,text=True).strip()
if pin!='59b716523f1ba73be12a9f0f51eb4c072b7fa523':
    raise ValueError(pin)
unit=src/'ggml/src/ggml-cpu/repack.cpp'
entry,=[r for r in json.loads((root/'build/compile_commands.json').read_text()) if Path(r['file'])==unit]
cwd=Path(entry['directory'])
text=unit.read_text()
subprocess.run(["clang","-march=armv9-a+sme","-fPIC","-O3","-ffp-contract=off","-Wall","-Werror",
                "-c","sme-k-stripe.c","-o",out/"stripe.o"],check=True)
preamble = """
#include <cstdlib>
#include <cstdio>
extern "C" int x2_stripe_available(void);
extern "C" void x2_stripe_pair(const unsigned char*,const unsigned char*,float*,int,int,int,int,int);
extern "C" void x2_stripe(const unsigned char*,const unsigned char*,float*,int,int,int,int,int);
"""
at=text.index("        ggml_barrier(params->threadpool);",text.index("    void forward_mul_mat("))
at=text.index("\n",at)
hook=r"""
        if (INTER_SIZE==8 && NB_COLS==8 && PARAM_TYPE==GGML_TYPE_Q8_K &&
            src0->type==GGML_TYPE_Q4_K && dst->type==GGML_TYPE_F32 &&
            ne00>0 && ne00<=9216 && ne00%256==0 && ne01%32==0 && ne11%32==0 &&
            ne01<=65536 && ne11<=4096 && ne12==1 && ne02==1 &&
            ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
            std::getenv("X2_SME_REPACK") && x2_stripe_available()) {
            if (!ith && std::getenv("X2_SME_TRACE"))
                std::fprintf(stderr,"stripe,%lld,%lld,%lld\n",(long long)ne01,(long long)ne00,(long long)ne11);
            // Two 32-row tiles must fit the 36-superblock input stripe together.
            const bool pair = std::getenv("X2_SME_PAIR") && ne11>=64 && ne00<=18*256;
            const auto stripe = pair ? x2_stripe_pair : x2_stripe;
            if (!ith && std::getenv("X2_SME_TRACE") && pair)
                std::fprintf(stderr,"pair,%lld,%lld,%lld\n",(long long)ne01,(long long)ne00,(long long)ne11);
            stripe((const unsigned char *)src0->data,(const unsigned char *)wdata,
                      (float *)dst->data,ne01,ne11,ne00,ith,nth);
            return;
        }
"""
text=preamble+text[:at]+hook+text[at:]
objects=[str(out/"stripe.o")]
if '--decode' in sys.argv[2:]:
    subprocess.run(["clang","-march=armv9-a","-O3","-ffp-contract=off","-fPIC","-Wall","-Werror",
                    "-c","oryon-gemv.c","-o",out/"decode.o"],check=True)
    objects.append(str(out/"decode.o"))
    original = '    ggml_gemv_q4_K_8x8_q8_K(n, s, bs, vx, vy, nr, nc);'
    if text.count(original)!=1:
        raise ValueError("unexpected gemv dispatch")
    text = 'extern "C" void x2_decode(int,float *,const void *,const void *,int);\n'+text.replace(original,r"""
    if (nr==1 && n>0 && n%256==0 && nc>0 && nc%8==0 && std::getenv("X2_NEON_DECODE")) {
        if (std::getenv("X2_DECODE_TRACE")) std::fprintf(stderr,"decode,%d,%d\n",nc,n);
        x2_decode(n,s,vx,vy,nc);
        return;
    }
"""+original)
copy=out/'repack.cpp'
copy.write_text(text)
cc=shlex.split(entry['command'])
obj=cc[cc.index('-o')+1]
cc[cc.index('-o')+1]=str(out/'profile.o')
cc[cc.index(str(unit))]=str(copy)
subprocess.run(cc,cwd=cwd,check=True)
ld=shlex.split((cwd/'CMakeFiles/ggml-cpu.dir/link.txt').read_text())
ld[ld.index(obj)]=str(out/'profile.o')
ld[ld.index('-o')+1]=str(out/'libggml-cpu.so.1')
ld=[arg for arg in ld if not arg.startswith('-Wl,--dependency-file=')]
subprocess.run(ld+objects,cwd=cwd,check=True)
