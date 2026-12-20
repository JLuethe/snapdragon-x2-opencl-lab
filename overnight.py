"""Local, resumable X2 CPU comparisons with a continuously updated report."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time

root = Path(__file__).resolve().parent
os.chdir(root)
out = Path(".lab/night")
out.mkdir(exist_ok=True)
matrix = [("ops", 12, 2048, 1), ("ops", 6, 2048, 1), ("ops", 18, 2048, 1),
          ("ops", 8, 2048, 1), ("ops", 12, 512, 1), ("ops", 12, 1024, 1),
          ("neon", 12, 2048, 1), ("clang", 12, 2048, 1), ("ops", 12, 2048, 0)]
jobs = [(v, t, u, fa, n) for n in (512, 2048, 4096, 8192, 16384)
        for v, t, u, fa in matrix if (n >= u or u == 2048) and (fa or n <= 4096)]
jobs = list(dict.fromkeys((v, t, min(n,u), fa, n) for v,t,u,fa,n in jobs))
jobs = [(turn, *job) for turn, group in enumerate((jobs, jobs[::-1]), 1) for job in group]
sensors = [p.parent/"temp" for p in Path("/sys/class/thermal").glob("thermal_zone*/type")
           if p.read_text().startswith("cpu-")]


def temp():
    if shutil.disk_usage(out).free <= 20 * 1024**3:
        raise RuntimeError("20 GiB disk reserve reached")
    values = [int(p.read_text()) for p in sensors]
    if not values or min(values) <= 0:
        raise RuntimeError("invalid CPU temperature telemetry")
    return max(values)/1000


def powered():
    return any((Path("/sys/class/power_supply")/f"qcom-battmgr-{name}"/"online").read_text().strip() == "1"
               for name in ("usb", "ac"))


def atom(path, text):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def report(status):
    runs = [json.loads(p.read_text()) for p in sorted(out.glob("run-*.json"))]
    lines = ["# X2 overnight measurements", "", status, "",
             f"{len(runs)} of {len(jobs)} CPU runs saved under the 450% service quota. Updated {time.strftime('%F %T %Z')}.",
             "", "Llama 3.2 1B Q4_0. Two passes in opposite orders, three samples per pass.",
             "Temperatures are sampled CPU sensor maxima. Generation tests use 64 tokens at zero depth.",
             "", "| Prompt | CPU build | Threads | Microbatch | FA | Passes | Median prompt tok/s | Median generation tok/s | Peak °C |",
             "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    grouped = {}
    for row in runs:
        grouped.setdefault(tuple(row["job"][1:]), []).append(row)
    def med(rows, key):
        vals = [s for row in rows for s in row[key]]
        return statistics.median(vals) if vals else 0
    for (v,t,u,fa,n), rows in sorted(grouped.items(), key=lambda pair: (pair[0][-1], -med(pair[1],"pp"))):
        decode = med(rows, "tg")
        lines.append(f"| {n} | {v} | {t} | {u} | {fa} | {len(rows)} | {med(rows,'pp'):.1f} | "
                     f"{f'{decode:.1f}' if decode else '—'} | {max(r['peak'] for r in rows):.1f} |")
    lines += ["", "Compare rows at the same prompt length. Only 512-token runs include a separate generation test.",
              "Six threads use cores 6–11. Eight use 6–13, twelve use 6–17, and eighteen use 0–17.",
              "Results stay local. The corresponding run files contain individual samples and a model hash."]
    atom(out/"morning.md", "\n".join(lines)+"\n")


def run(model):
    with model.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    for i, job in enumerate(jobs):
        turn,v,t,u,fa,n = job
        path = out/f"run-{i:03d}.json"
        if path.exists():
            old = json.loads(path.read_text())
            if old.get("quota") != 450 or old["job"] != list(job) or old["model"] != digest:
                raise ValueError("different existing experiment")
            continue
        while not powered() or temp() >= 58:
            report("Waiting for external power or cooler CPU.")
            time.sleep(30)
        report(f"Running pass {turn}, {v}, {t} threads, {n} tokens, microbatch {u}, FA {fa}.")
        cores = "0-17" if t == 18 else f"6-{5+t}"
        lib = (root/f".lab/{v}-cpu/bin/libggml-cpu.so.1").resolve(strict=True)
        cmd = ["taskset", "-c", cores, "env", "-u", "GGML_BACKEND_PATH", f"LD_PRELOAD={lib}",
               ".lab/host/bin/llama-bench", "-m", str(model), "-t", str(t), "-dev", "none",
               "-ngl", "0", "-nopo", "1", "-nkvo", "1", "-fa", str(fa), "-b", "2048", "-ub", str(u),
               "-p", str(n), "-n", "64" if n == 512 else "0", "-r", "3", "-o", "json"]
        peak = temp()
        start = time.monotonic()
        with (out/"current.log").open("w") as log, (out/"current.json").open("w") as dest:
            with subprocess.Popen(cmd, stdout=dest, stderr=log) as proc:
                try:
                    while proc.poll() is None:
                        peak = max(peak, temp())
                        if peak >= 80:
                            raise RuntimeError(f"temperature limit at {peak} C for {job}")
                        if not powered():
                            raise RuntimeError(f"external power lost for {job}")
                        if time.monotonic()-start > 600:
                            raise RuntimeError(f"600 second timeout for {job} at peak {peak} C")
                        time.sleep(0.2)
                finally:
                    if proc.poll() is None:
                        proc.kill()
                if proc.returncode:
                    raise RuntimeError(f"benchmark exit {proc.returncode}")
        data = json.loads((out/"current.json").read_text())
        expected = [(n,0)] + ([(0,64)] if n == 512 else [])
        if [(r["n_prompt"],r["n_gen"]) for r in data] != expected or not all(
                r["n_threads"] == t and r["n_ubatch"] == u and r["flash_attn"] == fa and
                r["n_gpu_layers"] == 0 and r["no_op_offload"] and len(r["samples_ts"]) == 3
                and min(r["samples_ts"]) > 0 for r in data):
            raise ValueError("benchmark settings or samples")
        atom(path, json.dumps(dict(job=job,quota=450,model=digest,peak=peak,pp=data[0]["samples_ts"],
                                   tg=data[1]["samples_ts"] if n == 512 else []))+"\n")
        report("Cooling between runs.")
        time.sleep(25)
    report("Completed both passes.")


if __name__ == "__main__":
    try:
        run(Path(sys.argv[1]).resolve(strict=True))
    except Exception as exc:
        report(f"Stopped. {exc}. See current.log and the service journal.")
        raise
