"""Generate document histories and optional 2K validation histories without running the original timing suites."""
import contextlib
import hashlib
import json
import sys
import tempfile
from pathlib import Path

from study import Worker, prompts


def main(model, extra):
    with tempfile.TemporaryDirectory(dir=".lab/cache") as tmp, contextlib.ExitStack() as stack:
        worker = Worker("htp-cpu", model.resolve(), Path(tmp).resolve(), stack)
        histories = [(2048, "document"), (16384, "document")]
        if extra:
            histories.extend([(2048, "code"), (2048, "reason")])
        for n, task in histories:
            tokens = prompts(worker, n, task)
            if len(tokens) != n:
                raise ValueError("wrong token count")
            path = Path(f".lab/{task}-{n}.txt")
            path.write_text(" ".join(map(str, tokens)) + "\n")
            print(path, hashlib.sha256(json.dumps(tokens).encode()).hexdigest())


if __name__ == "__main__":
    main(Path(sys.argv[1]), "--extra" in sys.argv[2:])
