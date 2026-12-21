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
text='#include <chrono>\n'+text
def wrap(call, tag, value, enabled, width):
    global text
    assert text.count(call)==1
    text=text.replace(call, f"""
                const auto start = std::chrono::steady_clock::now();
                {call}
                if ({enabled}) {{
                    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                        std::chrono::steady_clock::now()-start).count();
                    auto w = {value};
                    fprintf(stderr,"prof,{tag},%s,%s,%ld,%ld,%ld,%zu,%lld\\n",
                        w->name,ggml_type_name(w->type),(long)w->ne[1],(long)({width}),
                        (long)w->ne[0],ggml_nbytes(w),(long long)ns);
                }}
""")
wrap('auto OK            = tensor_traits->repack(tensor, data, size);','pack','tensor','true','0')
wrap('forward_mul_mat(params, op);','worker0','op->src[0]','params->ith==0','op->src[1]->ne[1]')
text=text.replace('case GGML_OP_MUL_MAT:\n                \n                const auto start',
                  'case GGML_OP_MUL_MAT: {\n                const auto start')
text=text.replace('return true;\n            case GGML_OP_MUL_MAT_ID:', 'return true; }\n            case GGML_OP_MUL_MAT_ID:')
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
subprocess.run(ld,cwd=cwd,check=True)
