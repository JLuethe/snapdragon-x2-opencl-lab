"""Relink the original host CPU backend with exactly one object changed."""

import json
import shlex
import subprocess
from pathlib import Path

root = Path(".lab").resolve()
cwd = root / "host/ggml/src"
args = shlex.split((cwd / "CMakeFiles/ggml-cpu.dir/link.txt").read_text())
obj = "CMakeFiles/ggml-cpu.dir/ggml-cpu/ops.cpp.o"
args[args.index(obj)] = str(root / "neon-cpu/ggml/src" / obj)
out = root / "ops-cpu/bin/libggml-cpu.so.1"
out.parent.mkdir(exist_ok=True, parents=True)
args[args.index("-o") + 1] = str(out)
subprocess.run(
    [s for s in args if not s.startswith("-Wl,--dependency-file")], cwd=cwd, check=True
)

# Negative control. Compile the same NEON ops.cpp with just simd_gemm forced scalar.

source = root / "stock/ggml/src/ggml-cpu"
header = (source / "simd-gemm.h").read_text()
marker = "#if defined(GGML_SIMD) && !defined(__ARM_FEATURE_SVE) && !defined(__riscv_v)"
assert header.count(marker) == 1
temp = root / "scalar-cpu"
temp.mkdir(exist_ok=True)
(temp / "simd-gemm.h").write_text(header.replace(marker, "#if 0"))
(temp / "ops.cpp").write_text((source / "ops.cpp").read_text())
db = json.loads((root / "neon-cpu/compile_commands.json").read_text())
(entry,) = (e for e in db if e["file"].endswith("/ggml-cpu/ops.cpp"))
command = shlex.split(entry["command"])
command[command.index(entry["file"])] = str(temp / "ops.cpp")
command[command.index("-o") + 1] = str(temp / "ops.o")
command.insert(1, "-I" + str(source))
subprocess.run(command, cwd=entry["directory"], check=True)
args[args.index(str(root / "neon-cpu/ggml/src" / obj))] = str(temp / "ops.o")
(temp / "bin").mkdir(exist_ok=True)
args[args.index("-o") + 1] = str(temp / "bin/libggml-cpu.so.1")
subprocess.run(
    [s for s in args if not s.startswith("-Wl,--dependency-file")], cwd=cwd, check=True
)
