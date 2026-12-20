"""Validate the lab runs and export measurements without model paths or generated text."""
import csv
import hashlib
import math
import re
import shutil
from pathlib import Path

accuracy = Path(".lab/accuracy")
tasks = ("document", "code", "reason")
extra = ("api", "bench", "graph")


def write(filename, header, rows, out):
    with (out / filename).open("w") as stream:
        w = csv.writer(stream, lineterminator="\n")
        w.writerow(header.split())
        w.writerows(rows)


def read(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def require(condition, context):
    if not condition:
        raise ValueError(context)


def handoff(path, cases, out):
    data = read(path)
    if data and "task" not in data[0]:
        require(cases == [("document", 2048)], path)
        for r in data:
            r["task"] = "document"
    expected = [(t, n, src, step) for t, n in cases for src in ("cpu", "device")
                for step in range(int(src == "cpu"), 9)]
    require([(r["task"], int(r["tokens"]), r["source"], int(r["step"])) for r in data] == expected, path)
    for r in data:
        require(r["top_match"] in {"0", "1"} and 0 <= float(r["nmse"]) < math.inf, r)
        if r["source"] == "cpu":
            require(float(r["nmse"]) == 0 and r["top_match"] == "1", r)
    shutil.copyfile(path, out / path.name)
    return [r for r in data if r["source"] == "device"]


def digest(ids):
    return hashlib.sha256(",".join(map(str,ids)).encode("ascii")).hexdigest()


def passes(r):
    return float(r["nmse"]) < .001 and r["top_match"] == "1"


references = {}
placement_lines = []


def placement(prefix, layers):
    log = prefix.with_suffix(".log").read_text()
    require(f"offloaded {layers}/17 layers" in log, prefix)
    placement_lines.append(prefix.stem)
    for line in log.splitlines():
        if re.match(r"load_tensors: (offloaded [1-9]| +OpenCL model buffer size)|"
                    r"ggml_opencl: opfilter regex|sched_reserve: graph: nodes = \d+, splits = [1-9]\d+,", line):
            placement_lines.append(line)
    return log


def logged(prefix, cases, layers, out):
    data = handoff(prefix.with_suffix(".csv"), cases, out)
    log = placement(prefix, layers)
    sizes = [int(n) for n in re.findall(r"sched_reserve: graph: nodes = \d+, splits = (\d+)", log)]
    require(sizes and max(sizes) > 1, prefix)
    counters, ids = {}, {}
    for line in log.splitlines():
        if not line.startswith(("counter,", "generated,")):
            continue
        kind, task, length, *values = line.split(",")
        if task == "single":
            task = "document"
        key = (task, int(length))
        require(key in cases, key)
        if kind == "counter":
            require(len(values) == 8 and key not in counters, line)
            counters[key] = [float(values[0]), *map(int, values[1:])]
        else:
            ref = (*key,values[0])
            require(ref not in ids and 1 <= len(values[1:]) <= 128, ref)
            ids[ref] = list(map(int,values[1:]))
    for task, n in cases:
        stats = counters[task,n]
        require(stats[0] > 0 and stats[1] > 0 and stats[3] > 0 and stats[-1] > 0, stats)
        cpu, gpu = (ids[task,n,kind] for kind in ("cpu","hybrid"))
        # Compare controls only within the same thread configuration.
        threads = 6 if prefix.stem in ("smoke", "api") or prefix.stem.endswith("-six") else 12
        if prefix.stem.endswith("-all"):
            threads = 18
        key = (task, n, threads)
        if key in references:
            require(cpu == references[key], f"changed CPU reference within {key}")
        references[key] = cpu
        first = next((i for i,(a,b) in enumerate(zip(cpu,gpu)) if a != b), min(len(cpu),len(gpu)))
        checks = sum(passes(r) for r in data if r["task"] == task and int(r["tokens"]) == n)
        yield [prefix.stem,task,n,max(sizes),*stats,checks,len(cpu),len(gpu),first,
               int(cpu == gpu),digest(cpu),digest(gpu),threads]


RUN_HEADER = ("run task tokens splits prefill_ms reads read_bytes writes write_bytes waits finishes "
      "kernels passed cpu_length hybrid_length common_prefix identical cpu_sha256 hybrid_sha256 threads")
