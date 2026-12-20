"""Share one Q8_0 pack only across consecutive Q4_0 consumers in one graph."""
from pathlib import Path
import sys

root = Path(sys.argv[1])
p = root / "cl-common.h"
s = p.read_text()
marker = "    cl_mem lab_scratch = nullptr;"
assert s.count(marker) == 1
p.write_text(s.replace(marker, marker + """
    const ggml_tensor * lab_input = nullptr;
    const ggml_tensor * lab_previous = nullptr;
    bool lab_share = getenv("LAB_NO_SHARE") == nullptr;"""))
p = root / "ggml-opencl.cpp"
s = p.read_text()
a = s.index("static ggml_status ggml_backend_opencl_graph_compute(")
b = s.index("    for (int i = 0; i < cgraph->n_nodes; i++) {", a)
c = s.index("\n", b)
if "--views" in sys.argv:
    # Reshapes, views, transposes and permutes do not write memory.
    c = s.index("        if ((node->flags", b)
p.write_text(s[:b] + """    backend_ctx->lab_input = nullptr;
""" + s[b:c] + """
        // Consume the old record once. Any intervening computation invalidates it.
        backend_ctx->lab_previous = backend_ctx->lab_input;
        backend_ctx->lab_input = nullptr;
""" + s[c:])
p = root / "ops/mul_mat.cpp"
s = p.read_text()
a = s.index("    cl_mem packed = backend_ctx->lab_prepare(count * 36);")
b = s.index("    CL_CHECK(clSetKernelArg(kernel,", a)
body = "".join("    " + line for line in s[a:b].splitlines(True) if line.strip())
body = body.replace("cl_mem packed =", "packed =")
p.write_text(s[:a] + """    cl_mem packed = backend_ctx->lab_scratch;
    if (!backend_ctx->lab_share || backend_ctx->lab_previous != src1 || ne11 == 1) {
""" + body + """    }
    if (ne11 > 1 && src1 != dst && !dst->view_src) backend_ctx->lab_input = src1;

""" + s[b:])
