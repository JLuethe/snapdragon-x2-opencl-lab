"""Assemble portable samples, preserving numerical failures and checking all comparisons."""

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
lab = root / ".lab"
out = root / "results/sprint"
variants = ("ops", "pr33924", "pr21958")
lengths = (512, 2048, 4096, 8192)


def read_csv(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open("w") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def collect_cpu():
    rates = []
    for run in (1, 2):
        for variant in variants if run == 1 else reversed(variants):
            rows = json.loads((lab / f"compare-{variant}-{run}.json").read_text())
            assert [r["n_prompt"] for r in rows] == list(lengths)
            for r in rows:
                assert r["n_threads"] == 12 and r["n_ubatch"] == 512
                assert r["flash_attn"] and r["repack"] and r["n_gpu_layers"] == 0
                assert r["build_commit"].startswith("5ceda6d") and not r["n_gen"]
                (rate,) = r["samples_ts"]
                rates.append(
                    {
                        "run": run,
                        "variant": variant,
                        "tokens": r["n_prompt"],
                        "tps": rate,
                    }
                )
    write_csv(out / "cpu.csv", rates)
    shapes = read_csv(lab / "shape.csv")
    write_csv(out / "shapes.csv", shapes)
    tests = []
    for v in variants:
        rows = read_csv(lab / ("opsfa.csv" if v == "ops" else f"fa-{v}.csv"))
        assert len(rows) == 3160
        assert all(
            r["backend_name"] == "CPU"
            and r["op_name"] == "FLASH_ATTN_EXT"
            and "type_K=f16," in r["op_params"]
            for r in rows
        )
        shape_hash = hashlib.sha256(
            "\n".join(sorted(r["op_params"] for r in rows)).encode()
        ).hexdigest()
        passed = sum(r["supported"] == "1" and not r["error_message"] for r in rows)
        unsupported = sum(r["error_message"] == "not supported" for r in rows)
        tests.append(
            {
                "variant": v,
                "passed": passed,
                "unsupported": unsupported,
                "failed": len(rows) - passed - unsupported,
                "cases_sha256": shape_hash,
            }
        )
    write_csv(out / "attention.csv", tests)


def collect_htp():
    rows = read_csv(lab / "long20.csv")
    ids = (lab / "long-ids.txt").read_text().splitlines()
    for r, line in zip(rows, ids, strict=True):
        tokens = list(map(int, line.split()))
        assert len(tokens) == int(r["tokens"])
        r["ids_hash"] = hashlib.sha256(json.dumps(tokens).encode()).hexdigest()
    write_csv(out / "htp.csv", rows)
    log = (lab / "long20.log").read_text()
    evidence = [
        line
        for line in log.splitlines()
        if line.startswith(
            (
                "load_tensors: offloaded ",
                "load_tensors:         HTP0 model buffer size",
                "llama_context: n_batch ",
                "llama_context: n_ubatch ",
                "state_read_meta: cell_count =",
            )
        )
    ]
    assert any("17/17" in line for line in evidence)
    (out / "placement.txt").write_text("\n".join(evidence) + "\n")
    (out / "routing.jsonl").write_bytes((lab / "fp16-service.jsonl").read_bytes())
    (out / "server.jsonl").write_bytes((lab / "worker20.jsonl").read_bytes())


def verify():
    shapes = read_csv(out / "shapes.csv")
    assert len(shapes) == 180
    for v in (*variants, "tail-control"):
        group = [r for r in shapes if r["variant"] == v]
        assert len({(r["m"], r["k"], r["n"]) for r in group}) == 45
        for r in group:
            mismatch = int(r["mismatched_elements"]) > 0
            assert mismatch == (
                v == "pr21958" and int(r["m"]) >= 4 and int(r["n"]) % 4 != 0
            )
    rates = read_csv(out / "cpu.csv")
    assert len(rates) == 24
    for variant in variants:
        means = []
        for n in lengths:
            pair = [
                r for r in rates if r["variant"] == variant and int(r["tokens"]) == n
            ]
            assert [r["run"] for r in pair] == ["1", "2"]
            assert all(0 < float(r["tps"]) < math.inf for r in pair)
            means.append(round(mean(float(r["tps"]) for r in pair), 2))
        print(variant, means)
    tests = read_csv(out / "attention.csv")
    assert [r["variant"] for r in tests] == list(variants)
    assert len({r["cases_sha256"] for r in tests}) == 1
    for r in tests:
        assert sum(int(r[k]) for k in ("passed", "failed", "unsupported")) == 3160
        print(r["variant"], r["passed"], "passed", r["failed"], "failed")
    rows = read_csv(out / "htp.csv")
    assert [int(r["tokens"]) for r in rows] == [16384, 32768]
    ref = json.loads((root / "results/isolation/document.jsonl").read_text())
    assert rows[0]["ids_hash"] == ref["ids_hash"]
    for r in rows:
        assert int(r["bytes"]) > 0 and all(
            0 < float(r[k]) < math.inf for k in ["gpu_ms", "cpu_ms", "transfer_ms"]
        )
        for key in ("pp", "next"):
            assert (
                0 <= float(r[key + "_tv"]) <= 1
                and 0 <= float(r[key + "_nmse"]) < math.inf
            )
        errors = [float(r[k]) for k in ("pp_nmse", "next_nmse")]
        print(
            r["tokens"],
            "CPU / (HTP+transfer)",
            round(
                float(r["cpu_ms"]) / (float(r["gpu_ms"]) + float(r["transfer_ms"])), 3
            ),
            "NMSE",
            errors,
            "pass",
            max(errors) < 0.001,
        )
    server = [
        json.loads(line) for line in (out / "server.jsonl").read_text().splitlines()
    ]
    assert len(server) == 2 and {r["mode"] for r in server} == {"htp-cpu", "htp"}
    for r in server:
        assert r["ids_hash"] == ref["ids_hash"] and r["n"] == 16384
        assert r["cpu_prompt"] == (1 if r["mode"] == "htp" else 16384)
        print(
            r["mode"],
            r["ttft_ms"],
            "correct flag",
            r["text"].strip().lstrip("`").startswith("--slot-save-path"),
        )
    long_route, regular = [
        json.loads(line) for line in (out / "routing.jsonl").read_text().splitlines()
    ]
    assert long_route["prompt_tokens"] > 2048 and long_route["route"] == "cpu"
    assert long_route["cpu_prompt_tokens"] == long_route["prompt_tokens"]
    assert [r["route"] for r in regular] == ["htp-fp16", "cpu", "htp-fp16"]
    assert all(r["cpu_prompt_tokens"] == 1 for r in regular if r["route"] == "htp-fp16")
    print("exact continuation", server[0]["text"] == server[1]["text"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--collect", action="store_true")
    if parser.parse_args().collect:
        out.mkdir(parents=True, exist_ok=True)
        collect_cpu()
        collect_htp()
    verify()
