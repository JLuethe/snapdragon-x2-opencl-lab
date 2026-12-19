"""Verify saved study coverage and report numerical gates independently of timings."""

import csv
import json
import math
import subprocess
import sys
from pathlib import Path
from statistics import mean, median

root = Path(__file__).resolve().parent
data = root / "results/study"


def table(filename):
    with (data / filename).open() as f:
        rows = list(csv.DictReader(f))
    assert rows
    return rows


def pairs(name, *args):
    output = subprocess.check_output([sys.executable, root / "analyze-study.py", *args])
    assert output == (data / name).read_bytes(), name
    return table(name)


main = pairs("pairs.csv")
assert len(main) == 24
reps = pairs("repeats.csv", "repeats.jsonl")
assert len(reps) == 6
for length in ("512", "2048"):
    rows = [r for r in reps if r["tokens"] == length]
    assert sorted(r["trial"] for r in rows) == ["1", "2", "3"]
    print(length, "median paired speedup", median(float(r["speedup"]) for r in rows))
    print(
        "CPU and HTP medians",
        *(median(float(r[k]) for r in rows) for k in ("cpu_ms", "hybrid_ms")),
    )

for model in ("qwen", "cascade"):
    assert (data / f"expert-{model}-fast.txt").read_bytes() == (
        root / f"results/followup/expert-{model}-cpu.txt"
    ).read_bytes()
checks = table("htp-logits.csv")
assert len(checks) == 16
assert {(int(r["tokens"]), int(r["round"])) for r in checks} == {
    (n, i) for n in [64, 512, 1024, 2048] for i in range(4)
}
control = table("control.csv")
assert len(control) == len(checks)
for ref, sample in zip(control, checks, strict=True):
    for field in ("tokens", "round", "bytes"):
        assert ref[field] == sample[field]
    for stage in ("pp", "next"):
        assert float(ref[stage + "_nmse"]) == 0 and ref[stage + "_top_match"] == "1"
for stage in ("pp", "next"):
    errors = [float(r[stage + "_nmse"]) for r in checks]
    assert all(math.isfinite(e) and e >= 0 for e in errors)
    print(
        stage,
        "max NMSE",
        max(errors),
        "below 0.001",
        sum(e < 0.001 for e in errors),
        "top matches",
        sum(int(r[stage + "_top_match"]) for r in checks),
    )

service = [
    json.loads(line) for line in (data / "service.jsonl").read_text().splitlines()
]
assert [[r["route"] for r in batch] for batch in service] == [
    ["htp", "cpu", "htp"],
    ["fallback", "cpu"],
    ["guard", "cpu", "guard"],
]
for batch in service:
    for r in batch:
        assert r["cpu_prompt_tokens"] == (
            1 if r["route"] in ("htp", "guard") else r["prompt_tokens"]
        )

assert (data / "fast-ops.csv").read_bytes() == (
    root / "results/followup/routed.csv"
).read_bytes()
for name, trials, count in [("fast.csv", 2, 4), ("ub.csv", 3, 4)]:
    rows = table(name)
    groups = {(r["run"], r["pp"], r["tg"]) for r in rows}
    assert len(groups) == count
    for key in sorted(groups):
        group = [r for r in rows if (r["run"], r["pp"], r["tg"]) == key]
        assert sorted(int(r["trial"]) for r in group) == list(range(1, trials + 1))
        rates = [float(r["tokens_per_second"]) for r in group]
        assert all(math.isfinite(v) and v > 0 for v in rates)
        print(*key, round(mean(rates), 2))
