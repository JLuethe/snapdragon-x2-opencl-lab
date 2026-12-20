"""Black-box, local tests of the public service route, cleanup and concurrency."""

import concurrent.futures
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def test(backend, failure):
    env = os.environ.copy()
    if failure:
        env["LAB_SIMULATE_WIDTH_MISMATCH"] = "1"
    proc = subprocess.Popen(
        [sys.executable, "serve.py", sys.argv[1], "--port", "0", "--backend", backend]
        + (["--threshold", "512"] if failure or backend == "guard" else []),
        stdout=subprocess.PIPE,
        text=True,
        env=env,
    )
    try:
        cfg = json.loads(proc.stdout.readline())
        key = Path(cfg["key_file"])
        assert key.stat().st_mode & 0o077 == 0
        secret = key.read_text()

        def ask(prompt, key_text=secret, **kw):
            req = urllib.request.Request(
                cfg["url"],
                data=json.dumps(dict(prompt=prompt, n_predict=12, **kw)).encode(),
                headers={
                    "Authorization": "Bearer " + key_text,
                    "Content-Type": "application/json",
                },
            )
            try:
                with opener.open(req, timeout=180) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                return e.code

        assert ask("hello", "wrong") == 401
        assert ask("") == 400 and ask("hello", filename="untrusted") == 400
        assert ask("x" * 300000) == 413
        short = "The capital of Italy is"
        long = (
            "Paris is in France. "
            * (160 if failure else 350 if backend in ("htp-fp16", "htp-verified") else 450)
            + "The capital of France is"
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            a, b = pool.map(ask, [long, short])
        assert b["route"] == "cpu" and "Rome" in b["content"], b
        assert a["route"] == ("fallback" if failure else backend), a
        assert a["cpu_prompt_tokens"] == (a["prompt_tokens"] if failure else 1)
        if backend == "htp-verified":
            assert a["verification"] == "match"
        if not failure:
            warm = ask("Hello " * 512 + "The capital of France is")
            assert warm["route"] == backend and warm["threshold"] == 512, warm
        if backend in ("htp-fp16", "htp-verified"):
            longer = ask("Hello " * 2050 + "The capital of France is")
            assert longer["route"] == "cpu" and longer["prompt_tokens"] > 2048, longer
            assert longer["cpu_prompt_tokens"] == longer["prompt_tokens"]
            print(json.dumps(longer), flush=True)
        assert not (key.parent / "transfer.bin").exists()
        print(json.dumps([a, b] if failure else [a, b, warm]), flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=20)
    assert not key.exists()


if __name__ == "__main__":
    if sys.argv[2:] in (["htp-fp16"], ["htp-verified"]):
        test(sys.argv[2], False)
    else:
        test("htp", False)
        test("lab", True)
        test("guard", False)
