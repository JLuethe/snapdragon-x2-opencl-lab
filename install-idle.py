"""Track all direct enqueue sites in the pinned private OpenCL module."""
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
header = root / "cl-common.h"
cpp = root / "ggml-opencl.cpp"
src = cpp.read_text()
a = src.index("    cl_event evt;", src.index("static void ggml_backend_opencl_synchronize(ggml_backend_t backend) {"))
b = src.index("\n}", a)
sync = src[a:b]
src = src[:a] + "    // LAB_SYNC" + src[b:]
cpp.write_text(src)
names = set()
for path in [*root.rglob("*.cpp"), *root.rglob("*.h")]:
    text = path.read_text()
    for op in set(re.findall(r"\b(clEnqueue\w+)\s*\(", text)):
        names.add(op)
        text = re.sub(r"\b"+op+r"\s*\(", "lab_"+op+"(", text)
    path.write_text(text)
macros = []
for op in sorted(names):
    if op in ("clEnqueueReadBuffer", "clEnqueueWriteBuffer"):
        macros.append(f"#define lab_{op}(q,m,b,...) lab_idle::transfer(q,b,[&](){{return {op}(q,m,b,__VA_ARGS__);}})")
    else:
        macros.append(f"#define lab_{op}(...) lab_idle::submit([&](){{return {op}(__VA_ARGS__);}})")
text = header.read_text()
pos = text.index("struct ggml_backend_opencl_context;")
header.write_text(text[:pos] + Path("queue-idle.h").read_text() + "\n".join(macros) + "\n" + text[pos:])
text = cpp.read_text()
marker = "    // LAB_SYNC"
assert text.count(marker) == 1
text = text.replace(marker, """    bool idle;
    const auto epoch = lab_idle::before(backend_ctx->queue, &idle);
    if (idle) return;
""" + sync + """
    lab_idle::after(backend_ctx->queue, epoch);""")
# Drop any completion record when creating a new queue, including a recycled handle.
marker = "    CL_CHECK((backend_ctx->queue = clCreateCommandQueue("
assert text.count(marker) == 1
pos = text.index("\n", text.index(marker))
cpp.write_text(text[:pos] + "\n    lab_idle::after();" + text[pos:])
