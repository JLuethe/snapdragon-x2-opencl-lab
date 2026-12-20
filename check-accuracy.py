"""Verify the saved handoff and activation replay records, including expected failures."""
import csv
import math
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/accuracy")


def rows(name):
    with (root / (name + ".csv")).open() as f:
        data = list(csv.DictReader(f))
    if not data or not all(math.isfinite(float(r["nmse"])) and float(r["nmse"]) >= 0 for r in data):
        raise ValueError(name)
    return data


def suite(name):
    data = rows(name)
    keys = [(r["task"], r["source"], int(r["step"])) for r in data]
    expected = [(task, src, i) for task in ("document", "code", "reason")
                for src in ("cpu", "device") for i in range(int(src == "cpu"), 9)]
    if keys != expected or any(r["tokens"] != "2048" or r["top_match"] not in ("0", "1") for r in data):
        raise ValueError(name)
    if any(float(r["nmse"]) or r["top_match"] != "1" for r in data if r["source"] == "cpu"):
        raise ValueError("CPU round trip failed")
    device = [r for r in data if r["source"] == "device"]
    good = [float(r["nmse"]) < .001 for r in device]
    top = [r["top_match"] == "1" for r in device]
    joint = sum(a and b for a, b in zip(good, top))
    print(name, sum(good), sum(top), joint, max(float(r["nmse"]) for r in device))
    if name in ("tile128-3", "tile128-2") and joint != 27:
        raise ValueError("Split regression")


print("configuration nmse_pass top_match both_pass peak_nmse")
for name in ("tile128-17", "q8both-17", "q8sum-17", "tile128-4", "tile128-3", "tile128-2"):
    suite(name)

print("replay Vcur-0 ffn_out-0 ffn_out-1")
for mode in ("tile128", "q8match", "q8both", "q8sum"):
    data = rows("replay-" + mode)
    if sorted(int(r["index"]) for r in data) != list(range(279)):
        raise ValueError(mode)
    projections = [r for r in data if r["op"] == "MUL_MAT"]
    if len(projections) != 113 or any(int(r["checked_inputs"]) <= 0 for r in projections):
        raise ValueError("Incomplete activation comparisons")
    by_name = {r["name"]: r["nmse"] for r in projections}
    print(mode, by_name["Vcur-0"], by_name["ffn_out-0"], by_name["ffn_out-1"])
