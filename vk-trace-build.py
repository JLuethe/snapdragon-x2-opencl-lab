"""Build a separate dispatch diagnostic using the pinned build's flags and objects."""
import json
from pathlib import Path
import shlex
import subprocess
import sys

rev = "d5e0eb68afd59d5b1270378611f51b24e396de95"
root = (Path(".lab/vk35275")/rev).resolve()
build = root/"build"
source = root/"src/ggml/src/ggml-vulkan/ggml-vulkan.cpp"
out = Path(sys.argv[1]).resolve()
out.mkdir()
src = source.read_text()
for kind, pipeline, anchor in [
    ("vector","dmmv","        ggml_vk_dispatch_pipeline(ctx, subctx, dmmv,"),
    ("matrix","pipeline","    ggml_vk_matmul(\n        ctx, subctx, pipeline,"),
]:
    start = src.index("static void ggml_vk_mul_mat_vec_q_f16(") if kind=="vector" else 0
    stop = src.index("\n}", start) if kind=="vector" else len(src)
    if src.count(anchor,start,stop) != 1:
        raise ValueError(anchor)
    marker = f'''    if (src0->type == GGML_TYPE_Q8_0) {{
        const auto & picked = {pipeline};
        std::string shader;
        if (picked->shader_data) {{
            for (size_t j=0; j<picked->shader_size && j<128; ++j) {{
                char c=picked->shader_data[j];
                if (c==' ') break;
                if (!(c=='_' || (c>='0' && c<='9') || (c>='a' && c<='z'))) {{
                    shader.clear();
                    break;
                }}
                shader+=c;
            }}
        }}
        fprintf(stderr, "X2_PIPE {kind} %lld %lld %lld %d %s %s\\n",
                (long long)src0->ne[0], (long long)src0->ne[1], (long long)src1->ne[1],
                int(ggml_prec_get_acc(dst) == GGML_PREC_F32), shader.empty() ? "unknown" : shader.c_str(), picked->name.c_str());
    }}
'''
    pos = src.index(anchor,start,stop)
    src = src[:pos]+marker+src[pos:]
unit = out/source.name
unit.write_text(src)
row, = [item for item in json.loads((build/"compile_commands.json").read_text())
        if Path(item["file"]).resolve() == source]
cwd = Path(row["directory"])
args = shlex.split(row["command"])
obj = args[args.index("-o")+1]
if args[-1] != str(source) or args[0] != "/usr/bin/c++" or not cwd.is_relative_to(build):
    raise ValueError("unexpected compile command")
args[-1] = str(unit)
args[args.index("-o")+1] = str(out/"trace.o")
args.extend(["-I"+str(source.parent), "-O1"])
link = shlex.split((cwd/"CMakeFiles/ggml-vulkan.dir/link.txt").read_text())
if link[0] != "/usr/bin/c++" or link.count(obj) != 1:
    raise ValueError("unexpected link command")
link = [x for x in link if not x.startswith("-Wl,--dependency-file=")]
link[link.index(obj)] = str(out/"trace.o")
lib = out/"libggml-vulkan.so"
link[link.index("-o")+1] = str(lib)
subprocess.run(args, cwd=cwd, check=True)
subprocess.run(link, cwd=cwd, check=True)
data = lib.read_bytes()
for kind in (b"vector", b"matrix"):
    if b"X2_PIPE "+kind not in data:
        raise ValueError("missing marker")
print("vector and matrix markers present")
