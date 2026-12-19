"""Single-session llama-server controller for local slot transfers and timings."""

import argparse
import contextlib
import http.client
import json
import os
import secrets
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class Worker:
    def __init__(
        self, kind, model, folder, stack, context=8192, timeout=120, private=False
    ):
        self.timeout = timeout
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.key = secrets.token_hex(24)
        name = kind + ".key"
        (folder / name).write_text(self.key)
        root = (
            Path("/tmp") / folder.name
            if kind in ("guard", "lab", "tile16", "tile32")
            else folder
        )
        args = [
            "--port",
            str(port),
            "--host",
            "127.0.0.1",
            "--api-key-file",
            str(root / name),
            "--slot-save-path",
            str(root) + "/",
            "--no-webui",
            "--no-warmup",
            "-np",
            "1",
            "-c",
            str(context),
            "-t",
            "12",
            "-fa",
            "on",
            "-m",
            str(model),
        ]
        if kind == "htp-cpu":
            cmd = ["./hexagon-server", "-dev", "none", "-ngl", "0", "--no-op-offload"]
        elif kind == "vulkan":
            cmd = [
                "./stock-run",
                "vulkan",
                "llama-server",
                "-dev",
                "Vulkan0",
                "-ngl",
                "99",
            ]
        elif kind in ("htp", "htp-fp16"):
            cmd = ["./hexagon-server", "-dev", "HTP0", "-ngl", "99"]
        else:
            cmd = ["./stock-run", kind, "llama-server"]
            cmd += (
                ["-dev", "none", "-ngl", "0", "--no-op-offload"]
                if kind == "cpu"
                else ["-dev", "GPUOpenCL", "-ngl", "99"]
            )
        with open(
            folder / f"{kind}.log" if private else f".lab/worker-{kind}.log", "wb"
        ) as log:
            env = None
            if kind == "htp-fp16":
                env = dict(
                    os.environ, GGML_HEXAGON_MM_SELECT="2", GGML_HEXAGON_FA_SELECT="0"
                )
            self.proc = subprocess.Popen(
                cmd + args, stdout=log, stderr=log, start_new_session=True, env=env
            )
        stack.callback(self.stop)
        for _ in range(300):
            if self.proc.poll() is not None:
                break
            try:
                with self.request("health") as response:
                    if json.load(response)["status"] == "ok":
                        return
            except OSError:
                pass
            time.sleep(0.2)
        self.stop()
        raise RuntimeError(f"Check .lab/worker-{kind}.log")

    def stop(self):
        if self.proc.poll() is None:
            os.killpg(self.proc.pid, signal.SIGTERM)
            try:
                self.proc.wait(5)
            except subprocess.TimeoutExpired:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()

    def request(self, route, data=None):
        body = None if data is None else json.dumps(data).encode()
        req = urllib.request.Request(
            self.url + "/" + route,
            body,
            headers={
                "Authorization": "Bearer " + self.key,
                "Content-Type": "application/json",
            },
        )
        return opener.open(req, timeout=self.timeout)

    def post(self, route, **data):
        with self.request(route, data) as response:
            return json.load(response)

    def erase(self):
        self.post("slots/0?action=erase")


def session_rss(worker):
    # The Rusticl launcher creates a separate mount namespace via bubblewrap.
    total = 0
    for stat in Path("/proc").glob("[0-9]*/stat"):
        try:
            if os.getsid(int(stat.parent.name)) == worker.proc.pid:
                total += sum(
                    int(line.split()[1])
                    for line in stat.with_name("status").read_text().splitlines()
                    if line.startswith("VmRSS:")
                )
        except OSError:
            continue
    return total


def run(args):
    with (
        tempfile.TemporaryDirectory(dir=".lab/cache") as tmp,
        contextlib.ExitStack() as stack,
    ):
        folder = Path(tmp).resolve()
        model = args.model.resolve(strict=True)

        def start_cpu():
            return Worker(
                "htp-cpu" if args.backend == "htp" else "cpu", model, folder, stack
            )

        cpu = start_cpu()
        gpu = None
        previous = []
        for text in args.prompt:
            ids = cpu.post("tokenize", content=text, add_special=True)["tokens"]
            reused = 0
            for a, b in zip(ids, previous):
                if a != b:
                    break
                reused += 1
            route = "cpu"
            transfer = startup = 0
            begin = time.monotonic()
            # BOS alone is common even between unrelated requests. Preserve a real cached prefix.
            if len(ids) - reused >= args.threshold and reused <= 1:
                try:
                    if args.serial:
                        cpu.stop()
                        cpu = None
                    if gpu is None:
                        gpu = Worker(args.backend, model, folder, stack)
                        startup = time.monotonic() - begin
                    gpu.erase()
                    gpu.post(
                        "completion",
                        prompt=ids,
                        id_slot=0,
                        n_predict=0,
                        cache_prompt=True,
                    )
                    before = time.monotonic()
                    state = "handoff.bin"
                    saved = gpu.post("slots/0?action=save", filename=state)
                    if saved["n_saved"] < len(ids) - 1:
                        raise ValueError("incomplete prefill")
                    if args.serial:
                        gpu.stop()
                        gpu = None
                        cpu = start_cpu()
                    restored = cpu.post("slots/0?action=restore", filename=state)
                    (folder / state).unlink()
                    if restored["n_restored"] != saved["n_saved"]:
                        raise ValueError("incomplete restore")
                    transfer = time.monotonic() - before
                    route = args.backend
                except (
                    OSError,
                    ValueError,
                    RuntimeError,
                    KeyError,
                    http.client.HTTPException,
                ) as error:
                    print(f"Retry on CPU after {error}", file=sys.stderr)
                    if gpu:
                        gpu.stop()
                        gpu = None
                    if cpu is None:
                        cpu = start_cpu()
                    cpu.erase()
                    route = "fallback"
            first = None
            output = ""
            with cpu.request(
                "completion",
                {
                    "prompt": ids,
                    "id_slot": 0,
                    "n_predict": args.tokens,
                    "temperature": 0,
                    "cache_prompt": True,
                    "stream": True,
                },
            ) as response:
                for line in response:
                    if not line.startswith(b"data: "):
                        continue
                    event = json.loads(line[6:])
                    if event.get("content") and first is None:
                        first = time.monotonic()
                    output += event.get("content", "")
                    if event.get("stop"):
                        break
            if first is None or not event.get("stop"):
                raise RuntimeError("Incomplete stream")
            t = event["timings"]
            rss = sum(session_rss(worker) for worker in (cpu, gpu) if worker)
            print(
                json.dumps(
                    {
                        "worker_rss_kib": rss,
                        "route": route,
                        "prompt": len(ids),
                        "cpu_prompt": t["prompt_n"],
                        "startup_ms": round(startup * 1000),
                        "transfer_ms": round(transfer * 1000),
                        "ttft_ms": round((first - begin) * 1000),
                        "decode_tps": t["predicted_per_second"],
                        "generated": t["predicted_n"],
                        "text": output,
                    }
                ),
                flush=True,
            )
            previous = ids


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("prompt", nargs="+", help="Full prompt for each turn")
    p.add_argument("--threshold", type=int, default=2048)
    p.add_argument(
        "--serial",
        action="store_true",
        help="Unload each model before starting the next worker",
    )
    p.add_argument("--tokens", type=int, default=32)
    p.add_argument(
        "--backend",
        choices=["guard", "lab", "tile16", "tile32", "htp"],
        default="guard",
    )

    def shutdown(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, shutdown)
    run(p.parse_args())
