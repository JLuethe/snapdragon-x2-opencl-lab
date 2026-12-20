"""Offline overnight checks, using existing measurements and the cached upstream tree."""
import csv
import hashlib
from pathlib import Path
import statistics
import subprocess
import os
import tempfile

root = Path(__file__).resolve().parent
os.chdir(root)
lab = Path(".lab")


def data(path):
    with open("results/"+path) as f:
        return list(csv.DictReader(f))


def patch_checks():
    repo = lab/"upstream-ci/mirror.git"
    with tempfile.TemporaryDirectory() as tmp:
        env = dict(os.environ, GIT_INDEX_FILE=tmp+"/index", GIT_NO_LAZY_FETCH="1")
        def git(*args):
            return subprocess.run(["git","-C",str(repo),*args], env=env, capture_output=True, text=True)
        ref = (lab/"upstream-ci/latest").resolve(strict=True).name
        print(f"10. Independent patch checks against cached llama.cpp {ref}.")
        git("read-tree",ref).check_returncode()
        for p in ("patches/argsort.patch","patches/moe.patch","patches/uniform.patch","rusticl.patch"):
            result = git("apply","--cached","--check",str(root/p))
            print("   -",p,"applies cleanly" if not result.returncode else result.stderr.splitlines()[0])


print("# Overnight stretch checks\n")
print("Offline analysis only. No device kernels launched and no GitHub writes.\n")
print("1. Four query heads share each KV head. Ideal reuse reduces logical K/V reads by up to 75% before cache effects.")
print("2. Dispatch counts for one 2K batch with 8K keys across 16 layers")
for limit in [65536,131072,262144]:
    print(f"   - {limit//8192} rows per slice, {16*(2048//(limit//8192))} launches")
print("3. Current long run used 2,576 attention launches and 64 pre-attention drains. Removing just the drains could save 2.4% of finishes. Stability is untested.")
bw = data("cache-study/bandwidth.csv")
for i,op in enumerate(["read","copy"]):
    a = [float(r["GB_s"]) for r in bw if r["operation"]==op and r["backend"]=="OpenCL"]
    print("4." if i==0 else "  ",f"GPU logical {op} median {statistics.median(a):.2f} GB/s. Streaming baseline only.")
print("5. Q4 unpacking alternatives. Median kernel times in ms")
for v in "1234":
    a = [float(r["median_ms"]) for r in data("attention/nibbles.csv") if r["vec"]==v and int(r["changed"])==0]
    assert len(a)==6
    print(f"   - Variant {v} measured {statistics.median(a):.3f}")
print("6. Validated 8K test fixtures, stored hashes only")
for name in ["api","bench","graph"]:
    ids = (lab/f"{name}-8192.txt").read_bytes()
    assert len(ids.split())==8192 and all(0<=int(x)<128256 for x in ids.split())
    print(f"   - {name} {hashlib.sha256(ids).hexdigest()}")
a,b = [(lab/f"layout/vl-{m}.txt").read_bytes() for m in ("cpu","q4idle")]
print("7. Qwen3-VL first different byte (one-based)",next((i for i,(x,y) in enumerate(zip(a,b),1) if x!=y), min(len(a),len(b))+1 if a!=b else "none"), "— logit margins need a new trace.")
print("8. Existing Qwen4 CPU and GPU samples in tok/s. Repeat in CPU/GPU/GPU/CPU order when supervised.")
for r in data("layout/bench.csv"):
    if r["run"].startswith("qwen-"):
        print(f"   - {r['run']} pp{r['pp']} tg{r['tg']} {r['sample1']}, {r['sample2']}")
print("9. Existing Hexagon checks at threshold 0.001 with top-token agreement")
for r in data("sprint/htp.csv"):
    print("   -",r["tokens"],"tokens",[(k,float(r[k+"_nmse"])<.001 and r[k+"_top_match"]=="1") for k in ("pp","next")])
patch_checks()
