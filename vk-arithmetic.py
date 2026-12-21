"""Recompile generated shader definitions offline. No device access."""
import csv
from pathlib import Path
import re
import subprocess
import sys

root = Path(".lab/vk35275/d5e0eb68afd59d5b1270378611f51b24e396de95")
sub = Path("ggml/src/ggml-vulkan")
source = root/"src"/sub/"vulkan-shaders"
variants = root/"build"/sub/"ggml-vulkan-shader-variants.cpp"
out = csv.writer(sys.stdout, lineterminator="\n")
out.writerow(["shader", "declared", "add16", "add32", "dot16", "dot32", "fma16", "fma32"])
seen = set()
for line in variants.open():
    match = re.fullmatch(r'const char (\w+)_data\[\] = "(.*)";', line.strip())
    if not match:
        continue
    name, spec = match.groups()
    vector = re.fullmatch(r"mul_mat_vec_(q8_0|q4_k|q5_0)_f(16|32)_f32(_subgroup(_no_shmem)?)?", name)
    if not vector and not re.fullmatch(r"matmul_f16(_f32)?(_f16acc)?", name):
        continue
    header, *flags = spec.rstrip().removesuffix(r"\n").split(r"\n")
    key, shader, mode = header.split()
    assert key == name and mode == "0"
    dtype = dict(x.split("=",1) for x in flags)["FLOAT_TYPE" if vector else "ACC_TYPE"]
    code = subprocess.check_output(["glslc", "--target-env=vulkan1.2", "-O",
                                   *["-D"+x for x in flags], str(source/shader), "-o", "-"])
    text = subprocess.check_output(["spirv-dis", "-"], input=code).decode()
    counts = []
    for op in ("OpFAdd", "OpDot", "OpExtInst"):
        for typ in ("half", "float"):
            counts.append(sum(bool(re.search(rf"{op} %(?:v\d+)?{typ}\b", row))
                              for row in text.splitlines() if op != "OpExtInst" or " Fma " in row))
    assert name not in seen and sum(counts)
    seen.add(name)
    out.writerow([name, dtype, *counts])
assert len(seen) == 22
