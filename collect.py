"""Convert completed llama-bench runs to a portable sample table."""
import csv
import json
import sys
from pathlib import Path

writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["run","commit","backend","model","threads","ngl","cpu_moe","repack","fa",
                 "pp","tg","depth","trial","tokens_per_second"])
for name in sys.argv[1:]:
    path = Path(name)
    rows = json.loads(path.read_text())
    if not rows:
        raise ValueError(f"No samples in {path}")
    for r in rows:
        for i, rate in enumerate(r["samples_ts"], 1):
            if not rate > 0:
                raise ValueError(f"Invalid sample in {path}")
            writer.writerow([path.stem, r["build_commit"], r["backends"], r["model_type"],
                             r["n_threads"], r["n_gpu_layers"], r["n_cpu_moe"], r["repack"],
                             r["flash_attn"], r["n_prompt"], r["n_gen"], r["n_depth"], i, rate])
