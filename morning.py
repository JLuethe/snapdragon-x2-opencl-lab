"""Summarize completed CPU pairs and the existing GPU traces without touching devices."""
import csv
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
night = root / ".lab/night"


def rows(file):
    with (root/file).open() as fp:
        return list(csv.DictReader(fp))


def gpu():
    runs = rows("results/attention/runs.csv")
    events = rows("results/attention/events.csv")
    print("## Prior GPU measurements")
    print("\nAll timings below come from the saved attention study. The scenarios change only attention time.")
    print("\n| Tokens | Prefill s | Attention share | Q4_0 share | Measured tok/s | 2× attention | 4× attention | Zero attention cost |")
    print("|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in ("q4stream-17-count-gpu","long"):
        data = [r for r in runs if r["run"] == name]
        times = [r for r in events if r["run"] == name]
        for row in data:
            if row["cpu_sha256"] != row["hybrid_sha256"] or row["passed"] != "9":
                raise ValueError("unverified result")
            if sum(int(t["launches"]) for t in times if t["task"] == row["task"]) != int(row["kernels"]):
                raise ValueError("missing kernel events")
        total = sum(float(r["prefill_ms"]) for r in data)/1000
        def seconds(kernel):
            return sum(int(t["total_ns"]) for t in times if t["kernel"] == kernel)/1e9
        att = seconds("lab_attention")
        dot = seconds("kernel_mul_mm_q4_0_f32_l4_lm")
        n = int(data[0]["tokens"])
        rates = [n*len(data)/(total-att*saved) for saved in (0,.5,.75,1)]
        print(f"| {n} | {total/len(data):.2f} | {att/total:.1%} | {dot/total:.1%} | " +
              " | ".join(f"{r:.1f}" for r in rates) + " |")
    print("\nThe final three columns are estimates in tokens/s. They assume unchanged matrix, transfer and queue costs.")


def cpu():
    pairs = {}
    for path in sorted(night.glob("run-*.json")):
        r = json.loads(path.read_text())
        turn, *key = r["job"]
        pairs.setdefault(tuple(key), {})[turn] = r
    print("\n## CPU results from completed pairs")
    print("\n| Prompt | Fastest median | Build | Threads | Microbatch | FA | Pass 2 vs 1 | Configurations paired |")
    print("|---:|---:|---|---:|---:|---:|---:|---:|")
    for n in (512,2048,4096,8192,16384):
        valid = [(median(p[1]["pp"] + p[2]["pp"]),k,p) for k,p in pairs.items() if k[-1]==n and len(p)==2]
        if valid:
            speed,(v,t,u,fa,_),p = max(valid)
            change = median(p[2]["pp"])/median(p[1]["pp"])-1
            print(f"| {n} | {speed:.1f} | {v} | {t} | {u} | {fa} | {change:+.1%} | {len(valid)} |")
    print("\nOnly settings with both passes are ranked. A winning median may reflect run variation.")
    print("\n" + (night/"morning.md").read_text())


if __name__ == "__main__":
    gpu()
    cpu()
    for filename in ("stretch.md", "kv.txt", "cascade.md"):
        if (night/filename).exists():
            print("\n"+(night/filename).read_text())
