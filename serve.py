"""Loopback completion endpoint. A single slot transaction owns both workers."""

import argparse
import contextlib
import http.client
import json
import os
import secrets
import signal
import tempfile
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from hybrid import Worker

CONTEXT = 18432
MAX_BYTES = 256 * 1024
FAILURES = (OSError, ValueError, RuntimeError, KeyError, http.client.HTTPException)


class Engine:
    def __init__(self, model, backend, threshold, folder, stack):
        self.model = model
        self.verify = backend == "htp-verified"
        self.backend = "htp-fp16" if self.verify else backend
        self.threshold = threshold
        self.folder = folder
        self.cpu_kind = "htp-cpu" if self.backend in ("htp", "htp-fp16") else "cpu"
        self.host = stack.enter_context(contextlib.ExitStack())
        self.device = stack.enter_context(contextlib.ExitStack())
        self.cpu = self.start(self.cpu_kind, self.host)
        self.gpu = None

    def start(self, kind, owner):
        owner.close()
        return Worker(kind, self.model, self.folder, owner, CONTEXT, 900, private=True)

    def restore(self, ids):
        if not self.gpu:
            self.gpu = self.start(self.backend, self.device)
        self.gpu.erase()
        self.gpu.post(
            "completion", prompt=ids, id_slot=0, n_predict=0, cache_prompt=True
        )
        path = self.folder / "transfer.bin"
        try:
            start = time.monotonic()
            saved = self.gpu.post("slots/0?action=save", filename=path.name)
            if saved["n_saved"] != len(ids):
                raise RuntimeError("short save")
            restored = self.cpu.post("slots/0?action=restore", filename=path.name)
            if restored["n_restored"] != len(ids):
                raise RuntimeError("short restore")
            return round(1000 * (time.monotonic() - start), 2)
        finally:
            path.unlink(missing_ok=True)

    def complete(self, prompt, count):
        start = time.monotonic()
        if self.cpu.proc.poll() is not None:
            self.cpu = self.start(self.cpu_kind, self.host)
        self.cpu.erase()
        ids = self.cpu.post("tokenize", content=prompt, add_special=True)["tokens"]
        if len(ids) + count > CONTEXT:
            raise OverflowError
        route = "cpu"
        transfer = 0
        data = {
            "prompt": ids,
            "n_predict": count,
            "id_slot": 0,
            "temperature": 0,
            "cache_prompt": True,
        }
        verification = "not-run"
        if self.verify:
            data["return_tokens"] = True
        threshold = self.threshold
        if threshold is None:
            cold, warm = {
                "htp": (2048, 512),
                "htp-fp16": (1536, 512),
                "guard": (8192, 2048),
                "lab": (8192, 4096),
                "vulkan": (2048, 2048),
            }[self.backend]
            threshold = warm if self.gpu is not None else cold
        # Longer prompts missed the numerical tolerance after KV import.
        limit = 2048 if self.backend == "htp-fp16" else CONTEXT
        if threshold <= len(ids) <= limit:
            try:
                transfer = self.restore(ids)
                result = self.cpu.post("completion", **data)
                if result["timings"]["prompt_n"] != 1:
                    raise RuntimeError("cache miss")
                route = self.backend
                if self.verify:
                    # Re-evaluate the whole prompt on an empty CPU slot, including every greedy step.
                    self.cpu.erase()
                    ref = self.cpu.post("completion", **dict(data, cache_prompt=False))
                    if ref["timings"]["prompt_n"] != len(ids):
                        raise RuntimeError("CPU verification did not evaluate the full prompt")
                    if (ref.get("tokens") and result.get("tokens") == ref["tokens"]
                            and len(ref["tokens"]) == ref["timings"]["predicted_n"]
                            and result["content"] == ref["content"]
                            and result["timings"]["predicted_n"] == ref["timings"]["predicted_n"]):
                        route = "htp-verified"
                        verification = "match"
                    else:
                        route = "cpu-reference"
                        verification = "mismatch" if ref.get("tokens") and result.get("tokens") else "missing-tokens"
                        result = ref
            except FAILURES:
                self.device.close()
                self.gpu = None
                self.cpu = self.start(self.cpu_kind, self.host)
                route = "fallback"
                transfer = 0
        if route in ("cpu", "fallback"):
            result = self.cpu.post("completion", **data)
        return {
            "content": result["content"],
            "route": route,
            "threshold": threshold,
            "prompt_tokens": len(ids),
            "cpu_prompt_tokens": result["timings"]["prompt_n"],
            "generated": result["timings"]["predicted_n"],
            "transfer_ms": transfer,
            "verification": verification,
            "total_ms": round(1000 * (time.monotonic() - start), 2),
        }


class Handler(BaseHTTPRequestHandler):
    timeout = 15

    def log_message(self, *args):
        pass

    def reply(self, status, payload):
        body = json.dumps(payload).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if not secrets.compare_digest(
            self.headers.get("Authorization", "").encode(), self.server.auth
        ):
            return self.reply(401, {"error": "authorization required"})
        if self.path != "/completion":
            return self.reply(404, {"error": "unknown endpoint"})
        try:
            size = int(self.headers.get("Content-Length", "0"))
            if (
                MAX_BYTES < size <= 4 * MAX_BYTES
                and "Transfer-Encoding" not in self.headers
            ):
                # Let a local client finish a bounded write before closing the socket.
                self.rfile.read(size)
            if size <= 0 or size > MAX_BYTES or "Transfer-Encoding" in self.headers:
                return self.reply(413, {"error": "invalid length"})
            request = json.loads(self.rfile.read(size))
            if not isinstance(request, dict) or set(request) - {"prompt", "n_predict"}:
                raise ValueError
            prompt = request["prompt"]
            count = request.get("n_predict", 64)
            if (
                not isinstance(prompt, str)
                or not prompt.strip()
                or type(count) != int
                or not 1 <= count <= 512
            ):
                raise ValueError
            prompt.encode()
        except (KeyError, ValueError, RecursionError):
            return self.reply(
                400, {"error": "expected prompt and optional n_predict (1 to 512)"}
            )
        try:
            result = self.server.engine.complete(prompt, count)
        except OverflowError:
            return self.reply(413, {"error": "context limit exceeded"})
        except FAILURES:
            return self.reply(503, {"error": "worker unavailable"})
        self.reply(200, result)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument(
        "--backend",
        choices=["htp", "htp-fp16", "htp-verified", "guard", "lab", "vulkan"],
        default="guard",
    )
    p.add_argument("--port", type=int, default=8091)
    p.add_argument("--threshold", type=int)
    args = p.parse_args()
    threshold = args.threshold
    if threshold is not None and threshold < 1:
        p.error("threshold must be positive")
    model = args.model.resolve(strict=True)
    if model.stat().st_size > 4 * 1024**3 or "-of-" in model.name:
        p.error("use a single small model for dual-worker inference")
    os.umask(0o077)

    def shutdown(*_):
        raise SystemExit

    signal.signal(signal.SIGTERM, shutdown)
    with (
        tempfile.TemporaryDirectory(dir=".lab/cache") as tmp,
        contextlib.ExitStack() as stack,
    ):
        folder = Path(tmp).resolve()
        with HTTPServer(("127.0.0.1", args.port), Handler) as server:
            key = secrets.token_hex(32)
            file = folder / "client.key"
            file.write_text(key)
            server.auth = ("Bearer " + key).encode()
            server.engine = Engine(model, args.backend, threshold, folder, stack)
            print(
                json.dumps(
                    {
                        "url": f"http://127.0.0.1:{server.server_port}/completion",
                        "key_file": str(file),
                    }
                ),
                flush=True,
            )
            server.serve_forever()


if __name__ == "__main__":
    main()
