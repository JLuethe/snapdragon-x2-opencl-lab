"""Export the original offload study using the shared handoff checks."""
import shutil
import statistics
import sys
from functools import partial
from pathlib import Path

import handoff_results as hr
from handoff_results import RUN_HEADER, accuracy, extra, passes, placement, placement_lines, read, require, tasks

out = Path(sys.argv[1] if len(sys.argv) > 1 else "results/offload")
out.mkdir(exist_ok=True, parents=True)
timing = Path(".lab/offload")
handoff = partial(hr.handoff, out=out)
logged = partial(hr.logged, out=out)
write = partial(hr.write, out=out)

placement(accuracy / "q4cpu-15-extra-mm", 15)
long = handoff(accuracy / "q4cpu-15-extra-mm.csv", [(t,n) for n in (2048,4096,8192) for t in extra])
for n in (2048,4096,8192):
    group = [r for r in long if int(r["tokens"]) == n]
    print(n, sum(map(passes,group)), max(float(r["nmse"]) for r in group))
rows = []
for mode in ("q4cpu-4-mm-count-control", "q4fast-4-mm-count-control", "q4fast-4-mm-count-gate",
             "q4gate-4-mm-count-gate", "q4gate-4-mm-count-gate-norm"):
    batch = list(logged(accuracy / mode, [(t,2048) for t in tasks], 4))
    rows += batch
    print(mode, "prefill ms", [r[4] for r in batch], "checks", sum(r[12] for r in batch),
          "responses", sum(r[16] for r in batch))
rows.extend(logged(timing / "api", [("api",8192)], 4))
rows.extend(logged(timing / "confirm", [("api",8192)], 4))
for trial in ("smoke", "q4fast-six", "q4gate-six"):
    if trial == "smoke" and not (timing / "smoke.csv").exists():
        continue  # exploratory run, before adding the scripted repeat
    rows.extend(logged(timing / trial, [("document",2048)], 4))
(out / "placement.txt").write_text("\n".join(placement_lines) + "\n")
write("runs.csv", RUN_HEADER, rows)
for name, count in (("screen",12),("paired",16),("direct",6)):
    path = timing / (name + ".csv")
    data = read(path)
    require(len(data)==count and all(int(r["changed"])==0 for r in data), path)
    if name == "paired":
        expected = [(4,8,0),(4,4,1),(4,4,1),(4,8,0)]*4
        require([tuple(int(r[k]) for k in ("tm","tn","packed")) for r in data]==expected, path)
        print("paired medians", [statistics.median(float(r["median_ms"]) for r in data
                                                  if int(r["packed"])==v) for v in (0,1)])
    shutil.copyfile(path,out/path.name)
