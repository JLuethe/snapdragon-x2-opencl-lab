"""Generate new histories from pinned sources using the package-matched tokenizer."""
import contextlib
import hashlib
import sys
import tempfile
from pathlib import Path
from study import Worker, prompts, tasks

tasks.update({
    "api": ("include/llama.h", "Which function frees the model? Give its C declaration."),
    "bench": ("tools/llama-bench/README.md", "Explain the difference between pp and tg in one sentence."),
    "graph": ("ggml/src/ggml.c", "Write a short example of creating an FP32 tensor in C."),
})
with tempfile.TemporaryDirectory(dir=".lab/cache") as tmp, contextlib.ExitStack() as stack:
    worker = Worker("htp-cpu", Path(sys.argv[1]).resolve(), Path(tmp).resolve(), stack)
    for n in (2048, 4096, 8192):
        for task in ("api", "bench", "graph"):
            ids = prompts(worker, n, task)
            if len(ids) != n:
                raise ValueError(task)
            path = Path(f".lab/{task}-{n}.txt")
            path.write_text(" ".join(map(str, ids)) + "\n")
            print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
