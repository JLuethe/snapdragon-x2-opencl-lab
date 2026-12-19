"""Audit the X2 cache and bandwidth samples. Numerical misses are measured outcomes."""
import csv
import math
import statistics
from pathlib import Path

root = Path(__file__).resolve().parent / "results/cache-study"


def read(name):
    with (root / (name + ".csv")).open() as f:
        return list(csv.DictReader(f))


def check_trace(name, n):
    rows = read(name)
    assert [(r["source"], int(r["step"])) for r in rows] == (
        [("cpu", i) for i in range(1, 9)] + [("device", i) for i in range(9)])
    assert all(int(r["tokens"]) == n for r in rows)
    assert all(float(r["nmse"]) == 0 and r["top_match"] == "1" for r in rows[:8])
    assert all(math.isfinite(float(r["nmse"])) and float(r["nmse"]) >= 0 for r in rows)
    print(name, "NMSE misses", [r["step"] for r in rows[8:] if float(r["nmse"]) >= .001],
          "top changes", [r["step"] for r in rows[8:] if r["top_match"] == "0"])


for mode in ("guard", "tile48", "htp", "q8match"):
    n = 16384 if mode == "htp" else 2048
    layers = read(mode + "-layers")
    assert [(r["type"], int(r["layer"])) for r in layers] == [(k, i) for k in "KV" for i in range(16)]
    for row in layers:
        assert 0 <= int(row["changed"]) <= int(row["total"]) == n * 512
        assert 0 <= float(row["nmse"]) < float("inf")
    swaps = read(mode + "-swap")
    assert len(swaps) == 48
    for domain in ("keys", "values", "0-3", "4-7", "8-11", "12-15"):
        trial = [r for r in swaps if r["cpu_replacement"] == domain]
        assert [int(r["step"]) for r in trial] == list(range(1, 9))
        assert all(0 <= float(r["nmse"]) < float("inf") for r in trial)
        print(mode, domain, "misses", sum(float(r["nmse"]) >= .001 for r in trial),
              "top matches", sum(int(r["top_match"]) for r in trial))

check_trace("q8match", 2048)
check_trace("split-tile48-5", 2048)
check_trace("split-htp-5", 16384)
check_trace("split-htp-2-static", 16384)
for suffix in ("-reason", "-code"):
    check_trace("split-tile48-5"+suffix, 2048)
for suffix in ("", "-reason", "-code"):
    split = "split-tile48-2" + suffix + "-static"
    check_trace(split, 2048)
    assert all(float(r["nmse"]) < .001 and r["top_match"] == "1" for r in read(split))
for name in ("CPU", "OpenCL"):
    for op in ("read", "copy"):
        rows = [r for r in read("bandwidth") if (r["backend"], r["operation"]) == (name, op)]
        assert [int(r["trial"]) for r in rows] == list(range(15))
        for r in rows:
            assert int(r["logical_bytes"]) == (128 << 20) * (1 if op == "read" else 2)
            assert math.isclose(float(r["GB_s"]), float(r["logical_bytes"])/float(r["seconds"])*1e-9,
                                abs_tol=.001)
        print(name, op, "GB/s", statistics.median(float(r["GB_s"]) for r in rows))

for name, count in (("limited", 12), ("3b", 12), ("experts", 16), ("sustained", 16), ("speed", 15), ("rates", 12)):
    rows = read(name)
    assert len(rows) == count, name
    assert all(0 < float(r["tokens_per_second"]) < float("inf") for r in rows)
    for run in sorted({r["run"] for r in rows}):
        for phase in ("pp", "tg"):
            rates = [float(r["tokens_per_second"]) for r in rows if r["run"] == run and int(r[phase]) > 0]
            if rates:
                print(run, phase, round(statistics.mean(rates), 2))

rates = read("rates")
assert [r["run"] for r in rates] == [name for name in ("1-tile48", "2-tile128", "3-tile128", "4-tile48") for i in range(3)]
assert all(int(r["pp"]) == 2048 for r in rates)
avg = {tile: statistics.mean(float(r["tokens_per_second"]) for r in rates if r["run"].endswith(tile))
       for tile in ["tile48", "tile128"]}
print("paired means", avg, "gain %", 100*(avg["tile128"]/avg["tile48"]-1))
check_trace("tile128", 2048)
assert (root / "tile128.csv").read_bytes() == (root.parent / "handoff/tile48.csv").read_bytes()
ops = read("tile128-ops")
assert sum(r["supported"] == "1" and not r["error_message"] for r in ops) == 122
assert sum(r["error_message"] == "not supported" for r in ops) == 42 and len(ops) == 164
telemetry = read("thermal")
assert len(telemetry) >= 60 and all(r["usb_online"] == "1" and r["battery_status"] == "Charging" for r in telemetry)
for field in ("gpu_max_C", "cpu_max_C", "battery_power_uW", "gpu_hz"):
    samples = [float(r[field]) for r in telemetry]
    print(field, min(samples), statistics.median(samples), max(samples))
