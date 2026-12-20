"""Check placement, numerical controls and operation counts before publishing."""
from collections import defaultdict
from pathlib import Path
import re
import shutil

from handoff_results import (RUN_HEADER, accuracy, logged, placement_lines, read,
                             require, tasks, write)

raw = Path(".lab/attention")
out = Path("results/attention")
layout = Path("results/layout")


def summarize(rows):
    require(sorted(int(r["index"]) for r in rows) == list(range(279)), "incomplete replay")
    for op, count in [("MUL_MAT", 113), ("ROPE", 32), ("FLASH_ATTN_EXT", 16)]:
        ops = [r for r in rows if r["op"] == op]
        require(len(ops) == count and all(r["buffer"] == "OpenCL" for r in ops), op)
        if op == "MUL_MAT":
            require(all(int(r["checked_inputs"]) > 0 for r in ops), "unchecked input")
    for r in rows:
        require(0 <= int(r["changed"]) <= int(r["elements"]) and
                0 <= float(r["nmse"]) < float("inf"), r)
    return [sum(int(r["changed"]) > 0 for r in rows),
            sum(int(r["changed"]) for r in rows if r["op"] == "ROPE"),
            sum(int(r["changed"]) for r in rows if r["op"] == "FLASH_ATTN_EXT"),
            max(float(r["nmse"]) for r in rows if r["op"] == "FLASH_ATTN_EXT")]


def replays():
    summary = [["original", *summarize(read(layout / "gpu-replay.csv"))]]
    for name in ("rope", "test1", "test2", "test3", "test4", "first", "precise", "stream"):
        path = raw / f"{name}.csv"
        stats = summarize(read(path))
        require(stats[1] == 0, name)
        if name in ("precise", "stream"):
            require(stats[0] == 0, name)
        summary.append([name, *stats])
        shutil.copyfile(path, out / path.name)
    write("replay.csv", "variant changed_nodes rope_values attention_values max_attention_nmse", summary, out)
    tiles = read(raw / "nibbles.csv")
    require([int(r["vec"]) for r in tiles] == [1, 2, 3, 4, 4, 3, 2, 1]*3, "sweep")
    require(all(int(r["changed"]) == 0 and float(r["median_ms"]) > 0 for r in tiles), "tile mismatch")
    shutil.copyfile(raw / "nibbles.csv", out / "nibbles.csv")


def slices(keys):
    rows = max(1, 262144 // keys)
    return (2048 + rows - 1) // rows


def profile(prefix, cases):
    runs = list(logged(prefix, cases, 17, out))
    log = prefix.with_suffix(".log").read_text()
    kv = re.findall(r"^llama_kv_cache: +OpenCL KV buffer size = +[0-9.]+ MiB$", log, re.M)
    require(kv and "lab angles initialized" in log, prefix)
    require(all(r[3] == 2 for r in runs), "unexpected graph splits")
    placement_lines.extend(kv + ["lab angles initialized"])
    events = []
    totals = defaultdict(list)
    for line in log.splitlines():
        if line.startswith("event,"):
            _, name, ns = line.split(",")
            totals[name].append(int(ns))
        if not line.startswith("counter,"):
            continue
        _, task, length, *rest = line.split(",")
        batches = int(length)//2048
        require(sum(map(len, totals.values())) == int(rest[-1]), prefix)
        expected = 16*sum(slices(n*2048) for n in range(1, batches+1))
        require(len(totals["lab_attention"]) == expected, (task, len(totals["lab_attention"]), expected))
        require(int(rest[-2]) == expected+16*batches, (task, "queue finishes"))
        for name, count in [("kernel_rope_norm_f32", 32),
                            ("kernel_mul_mm_q4_0_f32_l4_lm", 110)]:
            require(len(totals[name]) == count*batches, (name, task))
        packs = {"q4attn": 112, "q4share": 97, "q4stream": 81, "long": 81}
        require(len(totals["lab_pack"]) == packs[prefix.stem.split("-")[0]]*batches, prefix)
        events.extend([prefix.name, task, name, len(v), sum(v)] for name, v in sorted(totals.items()))
        totals.clear()
    require(not totals and len([r for r in events if r[2] == "lab_attention"]) == len(cases), prefix)
    return runs, events


def profiles():
    controls = {(r["task"], int(r["tokens"])): r["cpu_sha256"] for r in read(layout / "runs.csv")
                if r["run"] in ("q4exact-17-count-gpu", "confirm")}
    runs, events = [], []
    for tag in ("q4attn", "q4share", "q4stream", "long"):
        if tag == "long":
            prefix, cases = raw / tag, [("api", 8192)]
        else:
            prefix, cases = accuracy / f"{tag}-17-count-gpu", [(t, 2048) for t in tasks]
        batch, times = profile(prefix, cases)
        for r in batch:
            require(r[17] == controls[r[1], r[2]], "changed CPU response")
        runs.extend(batch)
        events.extend(times)
    write("runs.csv", RUN_HEADER, runs, out)
    write("events.csv", "run task kernel launches total_ns", events, out)
    (out / "placement.txt").write_text("\n".join(placement_lines) + "\n")


if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
    replays()
    profiles()
