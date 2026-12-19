"""Build the exact proposed headers as separate CPU modules on one lab host."""

import hashlib
import json
import shlex
import subprocess
import urllib.request
from pathlib import Path

root = Path(".lab").resolve()
host = root / "host"
source = root / "stock/ggml/src/ggml-cpu"
db = json.loads((host / "compile_commands.json").read_text())
(entry,) = (e for e in db if e["file"].endswith("/ggml-cpu/ops.cpp"))
cwd = host / "ggml/src"
for pr, commit, expected in [
    (
        33924,
        "81f12dde2988601219142cba7deba045b639649b",
        "fd0fff3cbfbc93eab329091de3ecd3a53406c103",
    ),
    (
        21958,
        "2ecb1833e2048f3bef40be77cc40897793688d74",
        "e2c7637a45c86e0e74c95e817ecc0f9f631b713b",
    ),
]:
    temp = root / f"pr{pr}-cpu"
    (temp / "bin").mkdir(exist_ok=True, parents=True)
    cache = root / f"{pr}.h"
    if not cache.exists():
        url = f"https://raw.githubusercontent.com/ggml-org/llama.cpp/{commit}/ggml/src/ggml-cpu/simd-gemm.h"
        with urllib.request.urlopen(url, timeout=30) as response:
            cache.write_bytes(response.read())
    data = cache.read_bytes()
    if hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() != expected:
        raise ValueError(f"Unexpected PR {pr} header")
    (temp / "simd-gemm.h").write_bytes(data)
    (temp / "ops.cpp").write_bytes((source / "ops.cpp").read_bytes())
    command = shlex.split(entry["command"])
    command[command.index(entry["file"])] = str(temp / "ops.cpp")
    command[command.index("-o") + 1] = str(temp / "ops.o")
    command.insert(1, "-I" + str(source))
    subprocess.run(command, cwd=entry["directory"], check=True)
    args = shlex.split((cwd / "CMakeFiles/ggml-cpu.dir/link.txt").read_text())
    args[args.index("CMakeFiles/ggml-cpu.dir/ggml-cpu/ops.cpp.o")] = str(temp / "ops.o")
    args[args.index("-o") + 1] = str(temp / "bin/libggml-cpu.so.1")
    subprocess.run(
        [s for s in args if not s.startswith("-Wl,--dependency-file")],
        cwd=cwd,
        check=True,
    )
    print(pr, expected, flush=True)
