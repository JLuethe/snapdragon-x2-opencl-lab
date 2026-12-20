"""Check the RMS, packing and handoff experiments before publishing sanitized results."""
import json
import shutil
import sys
from pathlib import Path

from handoff_results import (RUN_HEADER, accuracy, extra, logged, placement, placement_lines,
                             read, require, tasks, write)

source = Path(".lab/norm")
out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/norm")
out.mkdir(parents=True, exist_ok=True)

direct = read(source / "direct.csv")
require([(int(r["fused"]), int(r["threads"]), float(r["eps"])) for r in direct] ==
        [(f, t, e) for f, t in [(0, 64), (1, 256)] for e in (1e-5, 1e-6)], direct)
for r in direct:
    require(int(r["elements"]) == 8388608 and int(r["rows"]) == 4096 and
            all(float(r[k]) == 0 for k in ("changed_rows", "changed_elements", "max_abs", "nmse")), r)
shutil.copyfile(source / "direct.csv", out / "direct.csv")
packed = read(source / "pack-direct.csv")
require([(r["type"], int(r["k"])) for r in packed] ==
        [(fmt, k) for fmt in ("q4_0", "q4_1") for k in (32, 2048, 8192)], packed)
require(all(int(r["outputs"]) == 4355 and int(r["changed"]) == 0 for r in packed), packed)
shutil.copyfile(source / "pack-direct.csv", out / "pack-direct.csv")
for name in ("replay", "pack-replay"):
    log = placement(source / name, 15)
    require('opfilter regex = "ROPE|FLASH_ATTN_EXT"' in log, name)
    ops = read(source / (name + ".csv"))
    require([int(r["index"]) for r in ops] == list(range(279)), name)
    for op, count in [("RMS_NORM", 29), ("SWIGLU", 14)]:
        subset = [r for r in ops if r["op"] == op and r["buffer"] == "OpenCL"]
        require(len(subset) == count and all(int(r["changed"]) == 0 for r in subset), op)
    shutil.copyfile(source / (name + ".csv"), out / (name + ".csv"))
require(read(out / "replay.csv") == read(out / "pack-replay.csv"), "packing changed the replay")

short = [(t, 2048) for t in tasks]
long = [(t, n) for n in (2048, 4096, 8192) for t in extra]
runs = []
for prefix, cases, layers in [
        (accuracy / "q4gate-15-extra-mm-count-gate", long, 15),
        (accuracy / "q4gate-15-mm-count-gate", short, 15),
        (accuracy / "q4norm-4-mm-count-gate-norm", short, 4),
        (accuracy / "q4pack-4-mm-count-gate-norm", short, 4),
        (accuracy / "q4pack-15-mm-count-gate-norm", short, 15),
        (accuracy / "q4pack-15-extra-mm-count-gate-norm", long, 15),
        (accuracy / "q4pack-2-mm-count-gate-norm", short, 2),
        (accuracy / "q4pack-2-mm-count-gate-norm-all", short, 2),
        (source / "api", [("api", 8192)], 4)]:
    batch = list(logged(prefix, cases, layers, out))
    expected = "RMS_NORM|ROPE|FLASH_ATTN_EXT" if "q4gate" in prefix.name else "ROPE|FLASH_ATTN_EXT"
    require(f'opfilter regex = "{expected}"' in prefix.with_suffix(".log").read_text(), prefix)
    runs.extend(batch)
    rate = sum(r[2] for r in batch) * 1000 / sum(r[4] for r in batch)
    print(prefix.stem, round(rate, 2), "checks", sum(r[12] for r in batch),
          "responses", sum(r[16] for r in batch))
# The all-core control uses 18 workers only during prefill.
write("runs.csv", RUN_HEADER.replace(" threads", " prefill_threads decode_threads"),
      [r + [min(r[-1], 12)] for r in runs], out)
(out / "placement.txt").write_text("\n".join(placement_lines) + "\n")

samples = []
for mode, layers, threads, tags in [
        *((mode, n, t, ("start", "end")) for t in (12, 18) for mode, n in (("cpu", 0), ("q4pack", 2))),
        ("q4norm", 4, 12, ("start",)), ("q4pack", 4, 12, ("start",))]:
    for tag in tags:
        path = source / f"{tag}-{mode}-{layers}-{threads}.json"
        row, = json.loads(path.read_text())
        require(row["devices"] == ("GPUOpenCL" if layers else "none") and
                row["n_gpu_layers"] == layers and row["n_threads"] == threads and
                row["n_prompt"] == row["n_batch"] == row["n_ubatch"] == 2048 and
                row["no_kv_offload"] and row["no_op_offload"] and row["flash_attn"] and
                row["n_gen"] == 0 and len(row["samples_ts"]) == 3, path)
        if layers:
            log = path.with_suffix(".log").read_text()
            require(f"offloaded {layers}/17 layers" in log and
                    'opfilter regex = "ROPE|FLASH_ATTN_EXT"' in log, path)
        for i, rate in enumerate(row["samples_ts"]):
            samples.append([mode, layers, threads, tag, i+1, rate, row["build_commit"], row["test_time"]])
write("pp2048.csv", "mode layers threads block repeat tokens_per_s commit time", samples, out)
