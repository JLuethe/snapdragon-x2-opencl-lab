"""Check the saved experiments without requiring a GPU."""

import csv
import json
import math
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent / "results/isolation"


def table(name):
    with (root / name).open() as source:
        return list(csv.DictReader(source))


def rates(name, runs, count):
    for run in runs:
        rows = [r for r in table(name) if run in r["run"] and r["pp"] == "2048"]
        assert len(rows) == count
        assert all(r["fa"] == "1" and r["tg"] == "0" for r in rows)
        print(run, round(mean(float(r["tokens_per_second"]) for r in rows), 2))


rates(
    "cpu.csv",
    [
        "ab-stock",
        "ab-neon",
        "ab-clang",
        "ab-pkg",
        "check-ops",
        "check-scalar",
        "check-sve",
    ],
    2,
)
rates("opencl.csv", ["guard", "tile48"], 4)
assert len(table("blocks.csv")) == 44
metrics = ["pp_nmse", "next_nmse", "pp_centered", "next_centered", "pp_tv", "next_tv"]
samples = {}
for mode in ["default", "22", "23", "32", "11", "00", "20", "21", "guard", "tile48"]:
    rows = table("precision-" + mode + ".csv")
    assert [int(r["tokens"]) for r in rows] == [64, 512, 1024, 2048]
    samples[mode] = [[float(r[k]) for k in metrics] for r in rows]
    assert all(math.isfinite(v) and v >= 0 for row in samples[mode] for v in row)
    errors = [v for row in samples[mode] for v in row[:2]]
    matches = sum(int(r[k]) for r in rows for k in ("pp_top_match", "next_top_match"))
    print(
        mode,
        sum(v < 0.001 for v in errors),
        matches,
        max(errors),
        max(v for row in samples[mode] for v in row[-2:]),
    )
assert samples["22"] == samples["23"]
assert samples["default"] == samples["32"]
checks = table("htp20.csv")
assert {(int(r["tokens"]), int(r["round"])) for r in checks} == {
    (n, i) for n in [64, 512, 1024, 2048] for i in range(4)
}
assert len(checks) == 16
for r in checks:
    for stage in ["pp", "next"]:
        assert float(r[stage + "_nmse"]) < 0.001 and int(r[stage + "_top_match"]) == 1
doc = json.loads((root / "document.jsonl").read_text())
assert doc["cpu_prompt"] == 16384 and doc["mode"] == "cpu"
for file in ["htp.jsonl", "stock.jsonl"]:
    for line in (root.parent / "study" / file).read_text().splitlines():
        row = json.loads(line)
        if row["n"] == 16384:
            assert doc["ids_hash"] == row["ids_hash"]
print("CPU 16K ms", doc["ttft_ms"])
