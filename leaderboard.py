"""Validate one complete run and export only measurements and public build metadata."""
import csv
import json
import math
import re
import statistics
import sys
from pathlib import Path

devices = {"cpu": "none", "tile128": "GPUOpenCL", "vulkan": "Vulkan0", "htp": "HTP0"}
labels = dict(cpu="Oryon CPU", tile128="OpenCL · tile128", vulkan="Vulkan", htp="Hexagon · CPU attention")
source = Path(sys.argv[1] if len(sys.argv) > 1 else ".lab/league")
dest = Path(sys.argv[2] if len(sys.argv) > 2 else "results/x2")
dest.mkdir(exist_ok=True, parents=True)
digest = (source / "model.sha256").read_text().strip()
if digest != "fa0390e7c043f89ae1847bd6682d748041a99d4ef3de0e0b27d33b6af97a8be8":
    raise ValueError("Wrong model")
metrics = {(2048, 0): "pp2048", (4096, 0): "pp4096", (0, 32): "tg32"}
rows = []
for mode, device in devices.items():
    runs = json.loads((source / f"{mode}.json").read_text())
    log = (source / f"{mode}.log").read_text()
    if mode != "cpu" and "offloaded 17/17" not in log:
        raise ValueError(f"Missing placement for {mode}")
    remaining = metrics.copy()
    for r in runs:
        metric = remaining.pop((r["n_prompt"], r["n_gen"]))
        checks = dict(devices=device, n_threads=12, n_batch=2048, n_ubatch=2048,
                      flash_attn=1, model_type="llama 1B Q4_0", n_depth=0)
        for key, value in checks.items():
            if r[key] != value:
                raise ValueError((mode, key, r[key]))
        samples = r["samples_ts"]
        if (len(samples) != 3 or not all(math.isfinite(s) and s > 0 for s in samples)
                or not math.isclose(statistics.mean(samples), r["avg_ts"], rel_tol=1e-5)
                or not re.fullmatch("[a-f0-9]+", r["build_commit"])):
            raise ValueError(mode)
        rows.append(dict(backend=labels[mode], metric=metric, mean=round(r["avg_ts"], 2),
                         run1=samples[0], run2=samples[1], run3=samples[2],
                         revision=r["build_commit"], utc=r["test_time"], sha256=digest, **checks))
    if remaining:
        raise ValueError(remaining)

with (dest / "league.csv").open("w") as out:
    writer = csv.DictWriter(out, fieldnames=rows[0], lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
data = [{k: r[k] for k in ("backend", "metric", "mean", "run1", "run2", "run3", "revision")} for r in rows]
(dest / "leaderboard.html").write_text("""<!doctype html>
<html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>X2 inference leaderboard</title>
<style>
body{max-width:800px;margin:7vh auto;padding:0 5%;background:#101f30;color:#f5f5ee;font:17px/1.5 system-ui}
small,p{color:#b9cede}h1{font-size:clamp(28px,5vw,48px);line-height:1.12}
select{background:#edfff8;padding:9px;border-radius:6px;font:inherit}
section{margin:26px 0;font-variant-numeric:tabular-nums}strong{float:right}
div{height:12px;border-radius:4px;background:#5fdacc;margin:6px 0}
</style>
<small>SNAPDRAGON X2 / NATIVE LINUX</small><h1>Llama 3.2 1B · Q4_0</h1>
<label>Workload <select id="metric"><option value="pp2048">2,048 prompt tokens</option>
<option value="pp4096">4,096 prompt tokens</option><option value="tg32">32 generated tokens</option></select></label>
<main aria-live="polite"></main>
<p>Mean tokens/s over three runs · 12 threads · batch and microbatch 2,048 · flash attention on.
Generation starts with an empty cache. Hexagon uses its own build and CPU attention.
These are throughput tests. OpenCL and Hexagon can change generated tokens.
Hexagon generation here excludes CPU handoff and verification.</p>
<script>
const rows = """ + json.dumps(data) + """;
const choice = document.querySelector('select');
function draw(){
 const list = rows.filter(x=>x.metric===choice.value).sort((a,b)=>b.mean-a.mean);
 document.querySelector('main').innerHTML=list.map(x=>
 `<section><strong>${x.mean.toFixed(2)} t/s</strong>${x.backend}
 <div style="width:${100*x.mean/list[0].mean}%"></div>
 <small>${[x.run1,x.run2,x.run3].map(n=>n.toFixed(2)).join(' · ')} &nbsp; / &nbsp; ${x.revision}</small></section>`).join('');
}
choice.onchange=draw;draw();
</script></html>""")
