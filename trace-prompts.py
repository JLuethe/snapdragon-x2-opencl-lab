"""Generate the two document histories without running the original timing suites."""
import contextlib
import hashlib
import json
import sys
import tempfile
from pathlib import Path

from study import Worker, prompts


def main(model):
    with tempfile.TemporaryDirectory(dir=".lab/cache") as tmp, contextlib.ExitStack() as stack:
        worker = Worker("htp-cpu", model.resolve(), Path(tmp).resolve(), stack)
        for n in (2048, 16384):
            tokens = prompts(worker, n, "document")
            if len(tokens) != n:
                raise ValueError("wrong token count")
            path = Path(f".lab/document-{n}.txt")
            path.write_text(" ".join(map(str, tokens)) + "\n")
            print(path, hashlib.sha256(json.dumps(tokens).encode()).hexdigest())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
