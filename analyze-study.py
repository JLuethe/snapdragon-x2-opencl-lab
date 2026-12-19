"""Pair each offload with its own build and score probabilities only on common histories."""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean


def load(paths):
    rows = {}
    hashes = {}
    for path in paths:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = (row["mode"], row["n"], row["task"], row.get("trial", 0))
            assert key not in rows
            assert hashes.setdefault(key[1:3], row["ids_hash"]) == row["ids_hash"]
            assert row["cpu_prompt"] == (
                row["n"] if row["mode"] in ("cpu", "htp-cpu") else 1
            )
            assert row["ttft_ms"] > 0 and row["probs"] and len(row["probs"]) <= 64
            rows[key] = row
    return rows


def answer_check(row):
    """Score only the requested item. Never run model-generated code."""
    reply = row["text"].strip()
    if row["task"] == "reason":
        return reply.startswith("09:43")
    if row["task"] == "document":
        return reply.lstrip("`").startswith("--slot-save-path")
    expected = """if x < low:
        return low
    elif x > high:
        return high
    else:
        return x"""
    return reply.split("```")[0].strip() == expected


def validate_matrix(rows):
    sweep = [
        (512, "code"),
        (1024, "reason"),
        (2048, "document"),
        (4096, "code"),
        (8192, "reason"),
        (16384, "document"),
    ]
    expected = {
        (mode, n, task, 0)
        for mode in ("cpu", "guard", "vulkan", "htp-cpu", "htp")
        for n, task in sweep
    }
    expected.update(
        (mode, n, task, 0)
        for mode in ("htp-cpu", "htp")
        for n in (512, 1024, 2048)
        for task in ("code", "reason", "document")
    )
    if rows.keys() != expected:
        raise ValueError(f"Missing or unexpected rows: {rows.keys() ^ expected}")
    for key, row in rows.items():
        if not all(
            math.isfinite(v)
            for v in (row["ttft_ms"], row["decode_tps"], row["prefill_ms"])
        ):
            raise ValueError(key)
        if row["mode"] not in ("cpu", "htp-cpu") and (
            row["state_bytes"] <= 0 or row["transfer_ms"] <= 0
        ):
            raise ValueError(key)


def paired(rows):
    for (mode, n, task, trial), r in rows.items():
        if mode in ("cpu", "htp-cpu"):
            continue
        ref = rows[("htp-cpu" if mode == "htp" else "cpu", n, task, trial)]
        errors = []
        for (a, p), (b, q) in zip(ref["probs"], r["probs"]):
            if a != b:
                break
            errors.append(abs(math.exp(p) - math.exp(q)))
        common = len(errors)
        yield {
            "backend": mode,
            **({"trial": trial} if trial else {}),
            "tokens": n,
            "task": task,
            "cpu_ms": ref["ttft_ms"],
            "hybrid_ms": r["ttft_ms"],
            "speedup": round(ref["ttft_ms"] / r["ttft_ms"], 3),
            "transfer_ms": r["transfer_ms"],
            "decode_tps": round(r["decode_tps"], 2),
            "worker_rss_mib": round(r["rss_kib"] / 1024, 1),
            "peak_cpu_c": r["peak_c"]["cpu"],
            "peak_gpu_c": r["peak_c"]["gpuss"],
            "cpu_answer": int(answer_check(ref)),
            "hybrid_answer": int(answer_check(r)),
            "text_equal": int(ref["text"] == r["text"]),
            "common_tokens": common,
            "common_probability_mae": round(mean(errors), 6) if errors else "",
        }


if __name__ == "__main__":
    basedir = Path(__file__).parent / "results/study"
    paths = [basedir / name for name in (sys.argv[1:] or ["htp.jsonl", "stock.jsonl"])]
    data = load(paths)
    if not sys.argv[1:]:
        validate_matrix(data)
    pairs = list(paired(data))
    writer = csv.DictWriter(sys.stdout, fieldnames=pairs[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(pairs)
