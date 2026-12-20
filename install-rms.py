"""Apply the diagnostic reduction only to the copied OpenCL source tree."""
import sys
from pathlib import Path

root = Path(sys.argv[1])
kernel = root / "kernels/rms_norm.cl"
text = kernel.read_text()
for marker in ("    float4 sumf = 0;", *["    float sumf = 0;"] * 3):
    start = text.index(marker)
    end = text.index("    global float4 * y =", start)
    text = text[:start] + """    local float2 partial[256];
    float scale = lab_rms_scale((global float *)x, ne00, eps, partial);

""" + text[end:]
kernel.write_text(Path("rms-cpu.cl").read_text() + text)
cpp = root / "ops/rms_norm.cpp"
text = cpp.read_text().replace("const std::string & compile_opts = backend_ctx->kernel_compile_opts;",
                               'const std::string compile_opts = "-cl-std=CL3.0";')
if text.count("nth = MIN(nth, ne00);") != 2 or "kernel_compile_opts" in text:
    raise ValueError("RMS dispatch changed")
cpp.write_text(text.replace("nth = MIN(nth, ne00);", "nth = MIN(nth, MIN(ne00, 256));"))
