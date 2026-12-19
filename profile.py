"""Aggregate ggml's per-dispatch GPU event durations."""
import csv
import sys
from collections import defaultdict

times = defaultdict(list)
with open(sys.argv[1]) as f:
    for row in csv.DictReader(f, skipinitialspace=True):
        times[row["kernel name"]].append(float(row["exec duration (ms)"]))
total = sum(map(sum, times.values()))
if not total > 0:
    sys.exit("No GPU event data")
print("kernel,calls,total_ms,share_percent")
for name in sorted(times, key=lambda k: -sum(times[k])):
    elapsed = sum(times[name])
    print(f"{name},{len(times[name])},{elapsed:.6f},{100*elapsed/total:.3f}")
