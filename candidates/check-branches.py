"""Test the patched eligibility branch with a mock device and inspect shuffle expansions."""
from pathlib import Path
import subprocess
import sys
import tempfile

source = Path(sys.argv[1]).resolve() / "ggml/src/ggml-opencl"
host = (source / "ggml-opencl.cpp").read_text()
start = host.index("    // Core subgroups are optional")
end = host.index("    clGetDeviceInfo(dev_ctx->device, CL_DEVICE_GLOBAL_MEM_SIZE", start)
fixture = """
#include <cassert>
#include <cstring>
#include <string>
#define GGML_LOG_WARN(...)
#define CL_SUCCESS 0
using cl_uint = unsigned;
struct Device { int device; } d, *dev_ctx = &d;
int calls, status;
unsigned limit;
int clGetDeviceInfo(int,int,size_t,unsigned *out,void *) {
    ++calls;
    *out=limit;
    return status;
}
bool eligible(int version, std::string ext_buffer) {
    struct { int major; } opencl_c_version{version};
""" + host[start:end] + """
    return true;
}
int main() {
    assert(eligible(2,""));
    assert(eligible(3,"cl_khr_subgroups"));
    assert(eligible(3,"cl_intel_subgroups"));
    assert(calls==0);
    assert(!eligible(3,""));
    limit=16;
#ifdef CL_DEVICE_MAX_NUM_SUB_GROUPS
    assert(eligible(3,""));
    status=-30;
    assert(!eligible(3,""));
#else
    assert(!eligible(3,""));
    assert(calls==0);
#endif
}
"""
with tempfile.TemporaryDirectory() as td:
    for flags in ([], ["-DCL_DEVICE_MAX_NUM_SUB_GROUPS=1"]):
        exe = str(Path(td) / "mock")
        subprocess.run(["c++", "-std=c++17", "-x", "c++", *flags, "-", "-o", exe],
                       input=fixture, text=True, check=True)
        subprocess.run([exe], check=True)
print("PASS core, legacy, zero, query error and older-header eligibility cases")
kernel = source / "kernels/mul_mv_f16_f32_l4.cl"
for qcom, khr in [(True, False), (True, True), (False, True)]:
    flags = ["-DADRENO_GPU=1", "-DREQD_SUBGROUP_SIZE_64="]
    if qcom:
        flags.append("-Dcl_qcom_subgroup_shuffle")
    if khr:
        flags.append("-Dcl_khr_subgroup_shuffle")
    result = subprocess.check_output(["cpp", "-P", *flags, str(kernel)], text=True)
    decode = result.split("kernel void kernel_mul_mat_f16_f32_l4_dr_ls(", 1)[1]
    if "sub_group_shuffle_xor(" not in decode or ("qcom_sub_group_shuffle_xor(" in decode) != qcom:
        raise RuntimeError(f"unexpected expansion {qcom=} {khr=}")
    print("PASS decode shuffle preprocessing", f"{qcom=} {khr=}")
