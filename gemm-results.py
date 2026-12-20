"""Export sanitized event, accuracy and timing data from the X2 GEMM study."""
import json
import shutil
import statistics
import sys
from collections import defaultdict
from pathlib import Path

from handoff_results import (RUN_HEADER, accuracy, extra, handoff, logged, passes, placement,
                             placement_lines, read, require, tasks, write)

raw = Path(".lab/gemm")
out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/gemm")
out.mkdir(parents=True, exist_ok=True)
short = [(t, 2048) for t in tasks]
long = [(t, n) for n in (2048, 4096, 8192) for t in extra]
event_rows, alloc_rows, runs, samples = [], [], [], []


def check_placement(prefix, layers):
    log = placement(prefix, layers)
    require('opfilter regex = "ROPE|FLASH_ATTN_EXT"' in log, prefix)
    return log


def events(prefix, cases):
    times = defaultdict(list)
    alloc = None
    completed = []
    for line in prefix.with_suffix(".log").read_text().splitlines():
        kind, *args = line.split(",")
        if kind == "event":
            name, ns = args
            require(int(ns) >= 0, line)
            times[name].append(int(ns))
        elif kind == "allocated":
            require(alloc is None and len(args) == 3, line)
            alloc = list(map(int, args))
        elif kind == "counter":
            task, length, ms, *counters = args
            if task == "single":
                task = "document"
            completed.append((task, int(length)))
            count = sum(map(len, times.values()))
            require(alloc is not None and count == int(counters[-1]) > 0, prefix)
            alloc_rows.append([prefix.name, task, *alloc, count, ms])
            for kernel, values in sorted(times.items()):
                event_rows.append([prefix.name, task, kernel, len(values), sum(values)])
            times.clear()
            alloc = None
    require(not times and alloc is None and completed == cases, prefix)


for mode in ("q4pack", "q4reuse"):
    prefix = raw / mode
    require(all(map(passes, handoff(prefix.with_suffix(".csv"), short[:1], out))), prefix)
    check_placement(prefix, 4)
    events(prefix, short[:1])

direct = read(raw / "direct.csv")
require([(r["type"], int(r["n"]), int(r["k"])) for r in direct] ==
        [(kind, n, k) for kind, n in (("q4_0", 65), ("q4_0", 1), ("q4_1", 65))
         for k in (32, 2048, 8192)], direct)
require(all(int(r["changed"]) == 0 and int(r["outputs"]) == int(r["n"])*67 for r in direct), direct)
require(read(raw / "affine.csv") == direct, "Q4_1 block test failed")
for name in ("direct.csv", "affine.csv"):
    shutil.copyfile(raw / name, out / name)

for name, size in (("sweep", 105), ("wide", 64), ("paired", 12)):
    path = raw / (name + ".csv")
    data = read(path)
    require(len(data) == size and all(int(r["changed"]) == 0 and float(r["median_ms"]) > 0
                                     for r in data), path)
    if name == "paired":
        base, best = (64, 64, 4, 4, 0, 0), (32, 32, 2, 4, 0, 1)
        require([tuple(int(r[k]) for k in "bm bn tm tn strip vec".split()) for r in data] ==
                [base, best, best, base]*3, path)
        print("tile medians", [statistics.median(float(r["median_ms"]) for r in data if
                                                 int(r["bm"]) == b) for b in (64, 32)])
    shutil.copyfile(path, out / path.name)

for name in ("replay", "tile-replay", "vec-replay", "exact-replay"):
    path = raw / (name + ".csv")
    full = name == "exact-replay"
    check_placement(raw / name, 17 if full else 15)
    ops = read(path)
    require([int(r["index"]) for r in ops] == list(range(279)), name)
    require(all(int(r["changed"]) == 0 and float(r["nmse"]) == 0 for r in ops), name)
    weights = [r["weights"] for r in ops if r["op"] == "MUL_MAT" and r["buffer"] == "OpenCL"]
    expected = ["q4_0"]*98 + ["q6_K"]
    if full:
        expected = (["q4_0"]*6 + ["q4_1"])*2 + expected
    require(weights == expected, name)
    shutil.copyfile(path, out / path.name)

for mode, layers, cases, profiled in [
        ("q4reuse", 4, short, False), ("q4gemv", 15, short, True),
        ("q4tile", 3, short, True), ("q4tile", 4, short, True), ("q4tile", 15, short, True),
        ("q4tile", 15, long, False), ("q4vec", 17, short, True), ("q4vec", 4, short, True),
        ("q4exact", 17, short, True), ("q4exact", 17, long, False)]:
    suffix = "-extra" if cases == long else ""
    prefix = accuracy / f"{mode}-{layers}{suffix}-mm-count-gate-norm"
    batch = list(logged(prefix, cases, layers, out))
    require('opfilter regex = "ROPE|FLASH_ATTN_EXT"' in prefix.with_suffix(".log").read_text(), prefix)
    if profiled:
        events(prefix, cases)
    runs.extend(batch)
    data = [r for r in read(out / (prefix.name + ".csv")) if r["source"] == "device"]
    print(prefix.name, sum(map(passes, data)), max(float(r["nmse"]) for r in data),
          "matches", sum(r[16] for r in batch))

for mode, layers, tag in [
        ("cpu", 0, "start"), ("q4pack", 4, "start"), ("q4reuse", 4, "start"),
        ("q4gemv", 4, "start"), ("q4tile", 4, "start"), ("q4tile", 3, "start"),
        ("q4tile", 15, "start"), ("cpu", 0, "end"), ("q4vec", 4, "start"),
        ("q4vec", 17, "start"), ("cpu", 0, "confirm"), ("q4exact", 17, "start")]:
    prefix = raw / f"{tag}-{mode}-{layers}-12"
    row, = json.loads(prefix.with_suffix(".json").read_text())
    require(row["devices"] == ("GPUOpenCL" if layers else "none") and
            row["n_gpu_layers"] == layers and row["n_threads"] == 12 and
            row["n_prompt"] == row["n_batch"] == row["n_ubatch"] == 2048 and
            row["no_kv_offload"] and row["no_op_offload"] and row["flash_attn"] and
            row["n_gen"] == 0 and len(row["samples_ts"]) == 3, prefix)
    if layers:
        check_placement(prefix, layers)
    for i, rate in enumerate(row["samples_ts"], 1):
        samples.append([mode, layers, tag, i, rate, row["build_commit"], row["test_time"]])

write("runs.csv", RUN_HEADER, runs, out)
write("events.csv", "run task kernel calls nanoseconds", event_rows, out)
write("allocations.csv", "run task buffers bytes kernels_created submissions prefill_ms", alloc_rows, out)
write("pp2048.csv", "mode layers block repeat tokens_per_s commit time", samples, out)
(out / "placement.txt").write_text("\n".join(placement_lines) + "\n")
