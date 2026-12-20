"""Validate the lab runs and export measurements without model paths or generated text."""
import csv
import hashlib
import math
import re
import shutil
import statistics
import sys
from pathlib import Path

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/offload")
out.mkdir(exist_ok=True, parents=True)
timing = Path(".lab/offload")
accuracy = Path(".lab/accuracy")
tasks = ("document", "code", "reason")
extra = ("api", "bench", "graph")


def write(filename, header, rows):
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


def handoff(path, cases):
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


def logged(prefix, cases, layers):
    data = handoff(prefix.with_suffix(".csv"), cases)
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
        # The six- and twelve-thread CPU controls can choose different tokens.
        threads = 6 if prefix.stem in ("smoke", "api") or prefix.stem.endswith("-six") else 12
        key = (task, n, threads)
        if key in references:
            require(cpu == references[key], f"changed CPU reference within {key}")
        references[key] = cpu
        first = next((i for i,(a,b) in enumerate(zip(cpu,gpu)) if a != b), min(len(cpu),len(gpu)))
        checks = sum(passes(r) for r in data if r["task"] == task and int(r["tokens"]) == n)
        yield [prefix.stem,task,n,max(sizes),*stats,checks,len(cpu),len(gpu),first,
               int(cpu == gpu),digest(cpu),digest(gpu),threads]


placement(accuracy / "q4cpu-15-extra-mm", 15)
long = handoff(accuracy / "q4cpu-15-extra-mm.csv", [(t,n) for n in (2048,4096,8192) for t in extra])
for n in (2048,4096,8192):
    group = [r for r in long if int(r["tokens"]) == n]
    print(n, sum(map(passes,group)), max(float(r["nmse"]) for r in group))
references = {}
rows = []
for mode in ("q4cpu-4-mm-count-control", "q4fast-4-mm-count-control", "q4fast-4-mm-count-gate",
             "q4gate-4-mm-count-gate", "q4gate-4-mm-count-gate-norm"):
    batch = list(logged(accuracy / mode, [(t,2048) for t in tasks], 4))
    rows += batch
    print(mode, "prefill ms", [r[4] for r in batch], "checks", sum(r[12] for r in batch),
          "responses", sum(r[16] for r in batch))
rows.extend(logged(timing / "api", [("api",8192)], 4))
rows.extend(logged(timing / "confirm", [("api",8192)], 4))
for trial in ("smoke", "q4fast-six", "q4gate-six"):
    if trial == "smoke" and not (timing / "smoke.csv").exists():
        continue  # exploratory run, before adding the scripted repeat
    rows.extend(logged(timing / trial, [("document",2048)], 4))
(out / "placement.txt").write_text("\n".join(placement_lines) + "\n")
write("runs.csv", "run task tokens splits prefill_ms reads read_bytes writes write_bytes waits finishes "
      "kernels passed cpu_length hybrid_length common_prefix identical cpu_sha256 hybrid_sha256 threads", rows)
for name, count in (("screen",12),("paired",16),("direct",6)):
    path = timing / (name + ".csv")
    data = read(path)
    require(len(data)==count and all(int(r["changed"])==0 for r in data), path)
    if name == "paired":
        expected = [(4,8,0),(4,4,1),(4,4,1),(4,8,0)]*4
        require([tuple(int(r[k]) for k in ("tm","tn","packed")) for r in data]==expected, path)
        print("paired medians", [statistics.median(float(r["median_ms"]) for r in data
                                                  if int(r["packed"])==v) for v in (0,1)])
    shutil.copyfile(path,out/path.name)
