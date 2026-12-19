"""Check saved data before updating the lab report."""

import csv
import json
import math
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent / "results/followup"


def rows(filename):
    with (root / filename).open() as f:
        return list(csv.DictReader(f))


def turns(filename):
    return [json.loads(line) for line in (root / filename).read_text().splitlines()]


for name in ("routed", "mat"):
    counts = rows(name + ".csv")
    assert counts and not any(int(r["fail"]) for r in counts)
    print(
        name,
        sum(int(r["pass"]) for r in counts),
        "passed,",
        sum(int(r["unsupported"]) for r in counts),
        "unsupported",
    )
assert len(rows("tune.csv")) == 16
assert turns("fallback.jsonl")[0]["route"] == "fallback"
for mode in ("guard", "lab", "htp"):
    control = "htp" if mode == "htp" else "guard"
    ref = turns(f"turns-{control}-10000.jsonl")
    samples = turns(f"turns-{mode}-2048.jsonl")
    assert len(ref) == len(samples) == 4
    assert [x["route"] for x in samples] == ["cpu", mode, mode, "cpu"]
    assert [x["route"] for x in ref] == ["cpu"] * 4
    for x, y in zip(samples, ref):
        assert x["prompt"] == y["prompt"] and x["text"] and y["text"]
        assert math.isfinite(x["decode_tps"]) and x["decode_tps"] > 0
    for i in (1, 2):
        assert samples[i]["cpu_prompt"] == 1 and samples[i]["transfer_ms"] > 0
    assert samples[-1]["cpu_prompt"] < 10
    print(
        mode,
        "matches",
        [x["text"] == y["text"] for x, y in zip(samples, ref)],
        "first token ms",
        [x["ttft_ms"] for x in samples],
        "control",
        [x["ttft_ms"] for x in ref],
    )
for name in ("context", "experts", "tiles", "sustained"):
    groups = {}
    for r in rows(name + ".csv"):
        key = (r["run"], r["pp"], r["tg"])
        speed = float(r["tokens_per_second"])
        assert math.isfinite(speed) and speed > 0
        groups.setdefault(key, []).append(speed)
    assert groups
    for key, rates in groups.items():
        print(*key, len(rates), round(mean(rates), 2))

for model in ("qwen", "cascade"):
    reference = (root / f"expert-{model}-cpu.txt").read_bytes()
    assert reference and (root / f"expert-{model}-lab.txt").read_bytes() == reference
for tile in ("tile32", "tile16"):
    assert (root / f"{tile}.txt").read_bytes() == (root / "cpu.txt").read_bytes()
    assert not any(int(r["fail"]) for r in rows(tile + ".csv"))
assert not any(int(r["fail"]) for r in rows("argsort.csv"))
