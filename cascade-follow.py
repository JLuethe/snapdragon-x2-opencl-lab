"""Cascade follow-on using existing V1 files and offline V2 tools only."""
import csv
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

root = Path(__file__).resolve().parent
night = root/".lab/night"
v1 = Path.home()/"local-ai/nemotron-cascade-3-snapdragon"
v2 = Path.home()/"local-ai/cascade3-v2-research"
sys.path.insert(0, str(root.parent/"gguf-precision-lab"))
from gguf_lab.headers import local, Tensor
from gguf_lab.hardware import GIB, resolve
from gguf_lab.planner import cache_info, plan


def prepare():
    subprocess.run([sys.executable,"tests/v2.py"],cwd=v2,check=True)
    preview = subprocess.check_output([sys.executable,"research/v2/lab.py"],cwd=v2)
    (night/"cascade-preview.txt").write_bytes(preview)
    rows = []
    for name in ["cascade-3-Q4_K_M", "speed-q40", "speed-mixed"]:
        tensors, size, meta = local(v1/"models"/(name+".gguf"))
        padded = [Tensor(t.name,t.shape+(1,1),t.dtype) if ".attn_" in t.name else t for t in tensors]
        if cache_info(tensors,meta)[:2] != (6144,6) or cache_info(padded,meta) != cache_info(tensors,meta):
            raise ValueError(name)
        for n in [8192,16384,32768]:
            for gib in [24,32,48]:
                for repack in [False,True]:
                    result = plan(tensors,size,meta,resolve("snapdragon",gib*GIB),context=n,repack=repack)
                    mem = result["memory"]
                    budget = mem["weight_budget_bytes"]
                    rows.append([name,n,gib,repack,mem["kv_bytes"],size,budget,size<=budget])
    with (night/"cascade-fit.csv").open("w") as f:
        w=csv.writer(f)
        w.writerow("file tokens available_gib repack kv_bytes file_bytes single_copy_budget fits".split())
        w.writerows(rows)
    (night/"cascade.md").write_text(
        "## Cascade 3 follow-on\n\nValidated six attention layers on three GGUF headers with and without trailing unit axes. "
        "FP16 KV estimates are 48, 96 and 192 MiB at 8K, 16K and 32K, excluding recurrent state. "
        f"Saved {len(rows)} memory scenarios in cascade-fit.csv. These are estimates only. "
        "Offline V2 tests and preview completed. Reference checksum verification follows the CPU sweep.\n")


def verify():
    from overnight import powered, temp
    paths=v1/"results/kld"
    manifest=json.loads((paths/"base-complete.json").read_text())
    report=night/"cascade.md"
    def note(text):
        with report.open("a") as f:
            f.write("\n"+text+"\n")
    for key in ("code","wiki"):
        h=hashlib.sha256()
        with (paths/f"base-{key}.kld").open("rb") as f:
            while chunk:=f.read(8*1024**2):
                if not powered() or temp()>=80:
                    note("Reference verification stopped on the power or temperature guard.")
                    return
                h.update(chunk)
        if h.hexdigest()!=manifest[key]["sha256"]:
            note(f"{key} checksum differs. Do not use for V2.")
            raise ValueError(key)
        note(f"Verified {key} reference against the saved SHA-256 manifest.")
    free=shutil.disk_usage(v2).free/GIB
    note(f"{free:.1f} GiB free against the 160 GiB V2b planning estimate. No files downloaded or converted.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--verify"]:
        verify()
    else:
        prepare()
