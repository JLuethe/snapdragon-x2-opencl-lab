"""Export placement-checked layout and attention experiments without private paths."""
import hashlib
import json
import re
import shutil
from pathlib import Path
from collections import defaultdict

from handoff_results import (RUN_HEADER, accuracy, logged, placement_lines, read,
                             require, tasks, write)

raw = Path(".lab/layout")
out = Path("results/layout")


def order_stats(text):
    matches = re.findall(r"ordered,([^,\n]+),(\d+),([\d.]+)", text)
    require(len(set(x[0] for x in matches)) == len(matches), "duplicate reorder")
    return len(matches), sum(int(x[1]) for x in matches), round(sum(float(x[2]) for x in matches), 3)


def node(text, op, name=r"[^\n\[]+"):
    match = re.search(r"node #\d+ \( *" + op + r"\): *" + name + r"[^\n\[]*\[OpenC *\]", text)
    require(match, f"no GPU {op} node")
    return match[0]


def measurements(prefix, layers, suite):
    data = json.loads(prefix.with_suffix(".json").read_text())
    require([(r["n_prompt"], r["n_gen"]) for r in data] == suite, prefix)
    log = prefix.with_suffix(".log").read_text(errors="replace")
    if layers:
        require(f"offloaded {layers}/" in log, prefix)
    stats = order_stats(log)
    expected = {4: 21, 17: 110}[layers] if "q4layout" in prefix.name else 0
    require(stats[0] == expected, prefix)
    for r in data:
        require(r["n_gpu_layers"] == layers and r["n_threads"] == 12 and
                r["no_kv_offload"] and r["no_op_offload"] and r["flash_attn"], prefix)
        if r["n_prompt"] == 2048:
            require(r["n_ubatch"] == r["n_batch"] == 2048, prefix)
        else:
            require(not r["repack"] and r["load_mode"] == "mmap", prefix)
        require(len(r["samples_ts"]) == (3 if r["n_prompt"] == 2048 else 2) and
                min(r["samples_ts"]) > 0, prefix)
        yield [prefix.name, r["model_type"], layers, r["n_prompt"], r["n_gen"],
               *stats, r["avg_ts"], *r["samples_ts"], *([""] if len(suite) == 2 else [])]


def profiles():
    runs, events = [], []
    routes = {"mm-count-gate-norm": (0, 0), "count-gpu": (16, 32),
              "count-gpu-fa": (16, 0), "mm-count-gpu-rope": (0, 32)}
    for mode in ("q4exact", "q4idle", "q4layout", "q4mixed"):
        for route, (fa, rope) in routes.items():
            if mode != "q4exact" and (fa or rope):
                continue
            prefix = accuracy / f"{mode}-17-{route}"
            batch = list(logged(prefix, [(t, 2048) for t in tasks], 17, out))
            runs.extend(batch)
            totals = defaultdict(list)
            for kernel, ns in re.findall(r"^event,([^,]+),(\d+)$", prefix.with_suffix(".log").read_text(errors="replace"), re.M):
                totals[kernel].append(int(ns))
            require(sum(map(len, totals.values())) == sum(row[11] for row in batch), prefix)
            for k, count in [("flash_attn_f32_f16", fa), ("flash_attn_blk_f16", fa),
                             ("kernel_rope_norm_f32", rope)]:
                require(len(totals.get(k, [])) == len(tasks)*count, prefix)
            events.extend([prefix.name, k, len(v), sum(v)] for k, v in sorted(totals.items()))
    control = next(r for r in read(Path("results/gemm/runs.csv"))
                   if r["run"] == "q4exact-17-extra-mm-count-gate-norm"
                   and r["task"] == "api" and r["tokens"] == "8192")
    for tag in ("confirm", "mixed8k"):
        row, = logged(raw / tag, [("api", 8192)], 17, out)
        require(row[17] == control["cpu_sha256"], tag)
        runs.append(row)
    write("runs.csv", RUN_HEADER, runs, out)
    write("events.csv", "run kernel launches total_ns", events, out)
    (out / "placement.txt").write_text("\n".join(placement_lines) + "\n")


def benchmarks():
    rows, checks = [], []
    for layers in (4, 17):
        for mode in ("q4idle", "q4layout", "q4mixed"):
            tags = ["start", "end"]
            if layers == 17:
                if mode == "q4layout":
                    tags.remove("end")
                if mode == "q4idle":
                    tags.append("confirm")
            for tag in tags:
                rows.extend(measurements(raw / f"{tag}-{mode}-{layers}-12", layers, [(2048, 0)]))
    for tag, mode, layers in [("before", "cpu", 0), ("before", "q4exact", 4),
                              ("middle", "q4idle", 4), ("after", "q4exact", 4), ("after", "cpu", 0)]:
        rows.extend(measurements(raw / f"{tag}-{mode}-{layers}-12", layers, [(2048, 0)]))
    for model in ("vl", "qwen", "cascade"):
        dense = model == "vl"
        for mode in ("cpu", "q4idle" if dense else "fast"):
            prefix = raw / f"{model}-{mode}"
            rows.extend(measurements(prefix, 4 if dense and mode != "cpu" else 0, [(128, 0), (0, 16)]))
            data = prefix.with_suffix(".txt").read_bytes()
            require(data.strip(), prefix)
            if mode == "cpu":
                ref = data
            else:
                names = {"vl": ["Qcur-33 "], "qwen": ["ffn_moe_gate-39 ", "ffn_moe_up-39 ",
                         "ffn_moe_down-39 "], "cascade": ["ffn_moe_up-51 "]}[model]
                nodes = []
                for ext in (".check.log", ".log"):
                    log = prefix.with_suffix(ext).read_text(errors="replace")
                    op = "MUL_MAT" if dense else "MUL_MAT_ID"
                    nodes.append(" | ".join(node(log, op, name) for name in names))
                checks.append([prefix.name, *nodes, int(data == ref),
                               hashlib.sha256(ref).hexdigest(), hashlib.sha256(data).hexdigest()])
    write("models.csv", "run completion_node bench_node same_text cpu_sha256 device_sha256", checks, out)
    write("bench.csv", "run model layers pp tg reordered extra_bytes reorder_ms avg_ts sample1 sample2 sample3", rows, out)


def replay():
    path = raw / "gpu-replay.csv"
    items = read(path)
    require(sorted(int(r["index"]) for r in items) == list(range(279)), path)
    matrices = [r for r in items if r["op"] == "MUL_MAT"]
    require(len(matrices) == 113 and all(int(r["checked_inputs"]) > 0 for r in matrices), path)
    for op, expected in [("ROPE", 32), ("FLASH_ATTN_EXT", 16)]:
        require(sum(r["op"] == op and r["buffer"] == "OpenCL" for r in items) == expected, op)
    shutil.copyfile(path, out / path.name)


def probes():
    for form in ("packed", "vector", "mixed"):
        data = (raw / (form + ".csv")).read_text()
        require(data.endswith(f"test,{form},65536,0\n"), form)
        log = (raw / (form + ".log")).read_text()
        lines = [line for line in log.splitlines() if "dp4acc." in line]
        require(lines, form)
        (out / (form + ".csv")).write_text(data)
        (out / (form + ".txt")).write_text("\n".join(lines) + "\n")
    direct = read(raw / "direct.csv")
    require(sum(int(row["outputs"]) for row in direct) == 26331 and
            all(int(row["changed"]) == 0 for row in direct), "mixed dot arithmetic")
    shutil.copyfile(raw / "direct.csv", out / "direct.csv")


if __name__ == "__main__":
    out.mkdir(parents=True, exist_ok=True)
    replay()
    profiles()
    probes()
    benchmarks()
