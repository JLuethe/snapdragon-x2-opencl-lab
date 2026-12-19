"""Warm, independent slot transfers with package-matched CPU controls."""

import contextlib
import hashlib
import json
import os
import random
import sys
import tempfile
import threading
import time
from pathlib import Path

from hybrid import Worker, session_rss

clock = time.monotonic
tasks = {
    "code": (
        "src/llama-context.cpp",
        "Implement a Python function called clamp(x, low, high) returning x bounded by low and high. Return only the code.\n\n```python\ndef clamp(x, low, high):\n",
    ),
    "reason": (
        "tools/server/README-dev.md",
        "A build starts at 09:00. Compilation takes 18 minutes. Tests then run in parallel for 12 and 20 minutes. Packaging takes 5 minutes after both finish. What is the earliest finish time? Give HH:MM first.\nAnswer:",
    ),
    "document": (
        "tools/server/README.md",
        "According to the server documentation, what command-line flag specifies where to save the slot KV cache? Give the flag first.\nAnswer:",
    ),
}


def prompts(cpu, n, task):
    file, question = tasks[task]
    text = (Path(".lab/stock") / file).read_text()
    if task == "document":
        i = text.index("--slot-save-path")
        text = text[i - 240 :] + text[: i - 240]

    def tok(s, bos=False):
        return cpu.post("tokenize", content=s, add_special=bos)["tokens"]

    header = tok(
        "Read the following project material and then answer the question.\n", True
    )
    suffix = tok("\n\n" + question)
    text += "\n" + Path(".lab/stock/tools/server/README.md").read_text()
    body = tok(text if n > 16384 else text[:110000])
    if not len(header) + len(suffix) <= n <= len(body):
        raise ValueError(f"Insufficient prompt space for {task} at {n} tokens")
    return header + body[: n - len(header) - len(suffix)] + suffix


class Sensors:
    def __init__(self):
        self.data = []
        self.done = threading.Event()
        self.devices = [
            (p / "temp", (p / "type").read_text().split("-")[0])
            for p in Path("/sys/class/thermal").glob("thermal_zone*")
        ]

    def sample(self):
        while True:
            row = {}
            for path, name in self.devices:
                if name in ("gpuss", "cpu"):
                    try:
                        row[name] = max(row.get(name, 0), int(path.read_text()) / 1000)
                    except (OSError, ValueError):
                        pass
            self.data.append(row)
            if self.done.wait(0.5):
                return


def one(cpu, device, folder, ids, count=64):
    cpu.erase()
    if device:
        device.erase()
    start = clock()
    transfer = 0
    prefill = 0
    state_bytes = 0
    if device:
        device.post("completion", prompt=ids, n_predict=0, id_slot=0, cache_prompt=True)
        before = clock()
        prefill = before - start
        name = "transfer.bin"
        saved = device.post("slots/0?action=save", filename=name)
        restored = cpu.post("slots/0?action=restore", filename=name)
        (folder / name).unlink()
        assert saved["n_saved"] == restored["n_restored"] == len(ids)
        state_bytes = saved["n_written"]
        transfer = clock() - before
    first = None
    probs = []
    text = ""
    with cpu.request(
        "completion",
        {
            "prompt": ids,
            "stream": True,
            "n_probs": 5,
            "n_predict": count,
            "temperature": 0,
            "id_slot": 0,
            "cache_prompt": True,
        },
    ) as response:
        for line in response:
            if not line.startswith(b"data: "):
                continue
            e = json.loads(line[6:])
            if e.get("content") and first is None:
                first = clock()
            text += e.get("content", "")
            for p in e.get("completion_probabilities", []):
                probs.append([p["id"], p["logprob"]])
            if e.get("stop"):
                break
    t = e["timings"]
    if not device:
        prefill = t["prompt_ms"] / 1000
    assert (
        first and probs and e["stop"] and t["prompt_n"] == (1 if device else len(ids))
    ), t
    return {
        "ttft_ms": round(1000 * (first - start), 2),
        "prefill_ms": round(prefill * 1000, 2),
        "transfer_ms": round(transfer * 1000, 2),
        "state_bytes": state_bytes,
        "cpu_prompt": t["prompt_n"],
        "decode_tps": t["predicted_per_second"],
        "text": text,
        "probs": probs,
        "rss_kib": sum(session_rss(w) for w in (cpu, device) if w),
    }


def study(model, modes, full):
    rng = random.Random(90)
    with (
        tempfile.TemporaryDirectory(dir=".lab/cache") as tmp,
        contextlib.ExitStack() as stack,
    ):
        folder = Path(tmp).resolve()
        workers = {k: Worker(k, model, folder, stack, 18432, 900) for k in modes}
        cpu = workers[modes[0]]
        for w in workers.values():
            w.post(
                "completion", prompt="Welcome to the lab", n_predict=1, temperature=0
            )
        matrix = [
            (512, "code"),
            (1024, "reason"),
            (2048, "document"),
            (4096, "code"),
            (8192, "reason"),
            (16384, "document"),
        ]
        if full:
            matrix += [
                (n, t) for n in (512, 1024, 2048) for t in tasks if (n, t) not in matrix
            ]
        repeat = os.getenv("STUDY_REPEAT") == "1"
        if repeat:
            matrix = [(512, "code"), (2048, "document")] * 3
        if os.getenv("STUDY_DOCUMENT_16K") == "1":
            if repeat:
                raise ValueError("Choose one study mode")
            matrix = [(16384, "document")]
        for index, (n, task) in enumerate(matrix):
            ids = prompts(cpu, n, task)
            assert len(ids) == n
            order = modes[:]
            rng.shuffle(order)
            if index < int(os.getenv("STUDY_SKIP", "0")):
                continue
            for kind in order:
                print(kind, n, task, file=sys.stderr, flush=True)
                sensors = Sensors()
                thread = threading.Thread(target=sensors.sample, daemon=True)
                thread.start()
                try:
                    row = one(
                        cpu, None if kind == modes[0] else workers[kind], folder, ids
                    )
                finally:
                    sensors.done.set()
                    thread.join()
                peaks = {
                    k: max(x.get(k, 0) for x in sensors.data) for k in ("gpuss", "cpu")
                }
                print(
                    json.dumps(
                        dict(
                            mode=kind,
                            **({"trial": 1 + index // 2} if repeat else {}),
                            n=n,
                            task=task,
                            peak_c=peaks,
                            ids_hash=hashlib.sha256(
                                json.dumps(ids).encode()
                            ).hexdigest(),
                            **row,
                        )
                    ),
                    flush=True,
                )


if __name__ == "__main__":
    import signal

    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    study(
        Path(sys.argv[1]).resolve(strict=True), sys.argv[2:], sys.argv[2] == "htp-cpu"
    )
