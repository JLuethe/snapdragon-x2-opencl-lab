"""Recompute long prompt and KV transfer medians from the published samples."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean, median

root = Path(__file__).resolve().parent / "results"
starts = defaultdict(list)
with (root / "bench/long.csv").open() as source:
    for row in csv.DictReader(source):
        starts[row["run"], int(row["pp"])].append(float(row["tokens_per_second"]))
for mode in ("cpu", "x2", "vulkan", "vk0"):
    for n in (512, 2048):
        runs = [starts[f"long-{i}-{mode}", n] for i in (1, 2, 3)]
        if any(len(run) != 2 for run in runs):
            raise ValueError(f"Incomplete samples for {mode} pp{n}")
        print(f"{mode} pp{n} {median(map(mean, runs)):.2f} tokens/s")

with (root / "validation/handoff.csv").open() as source:
    samples = list(csv.DictReader(source))
for n in (64, 512, 1024, 2048):
    rows = [r for r in samples if int(r["tokens"]) == n and int(r["round"]) > 0]
    if sorted(int(r["round"]) for r in rows) != [1, 2, 3]:
        raise ValueError(f"Incomplete transfer samples for {n}")
    if any(float(r[k]) >= 0.001 or r[top] != "1" for r in rows
           for k, top in (("pp_nmse", "pp_top_match"), ("next_nmse", "next_top_match"))):
        raise ValueError(f"Logit check failed for {n}")
    cpu = median(float(r["cpu_ms"]) for r in rows)
    transfer = median(float(r["transfer_ms"]) for r in rows)
    hybrid = median(float(r["gpu_ms"]) + float(r["transfer_ms"]) for r in rows)
    print(f"{n} tokens CPU {cpu:.2f} ms, hybrid {hybrid:.2f} ms (transfer {transfer:.2f} ms)")
