"""Join archived device decisions to independently reconstructed CPU margins."""
import csv
import math
from pathlib import Path
import sys

root=Path("results/precision")
def read(name):
    with (root/name).open() as f:
        return list(csv.DictReader(f))


refs=read("cpu-gaps.csv")
seed,=read("seed-gaps.csv")
assert [int(r["id"]) for r in refs]==list(range(100))
restore=read("restore-margins.csv")
assert len(restore)==4
for i,r in enumerate(restore):
    assert int(r["id"])==i
    for field in ("cpu_prompt","cpu_next"):
        assert refs[60+i][field]==r[field]
modes={"ordinary","first100","attn100","ffn100","hundred","full32-hundred"}
rows=read("observations.csv")
extra=read("restore-mask.csv")
assert len(extra)==4
for r in extra:
    rows.append(dict(r,experiment="restore",id=str(60+int(r["id"]))))
failures=[]
flips=[]
margins={}
seen=set()
for r in rows:
    name=r["experiment"]
    i=int(r["id"])
    assert (name,i) not in seen and r["seen"]==r["mask"]
    seen.add((name,i))
    is_seed=name not in modes|{"free","restore"}
    ref=seed if is_seed else refs[i]
    assert r["n"]==ref["n"] and (not is_seed or i==0)
    layers=" ".join(str(j) for j in range(16) if int(r["mask"]) & (1<<j)) or "none"
    if name=="full32-hundred":
        layers="F16 disabled"
    for phase,col in [("pp","cpu_prompt"),("next","cpu_next")]:
        gap=float(ref[col])
        error=float(r[phase+"_nmse"])
        assert math.isfinite(gap) and math.isfinite(error) and min(error,gap)>=0
        flip=int(r[phase+"_match"])==0
        if name in modes:
            margins.setdefault((i,phase),[gap,0])[1]+=flip
            if flip:flips.append((i,phase,gap,name))
        if flip or error>=.001:
            failures.append([name,"seed" if is_seed else str(i),phase,layers,r["scope"],int(flip),gap,error])
assert all((m,i) in seen for m in modes for i in range(100))
assert len(margins)==200
failures.sort(key=lambda r:(-r[5],r[6],-r[7],r[0]))
out=csv.writer(sys.stdout,lineterminator="\n")
out.writerow("rank policy prompt step requested_layers projection_family winner_changed cpu_gap nmse".split())
for j,r in enumerate(failures,1):
    out.writerow([j,*r])
print(len(rows),"pairs",len(failures),"failed steps",len(flips),"main flips",file=sys.stderr)
for lo,hi in [(0,.05),(.05,.1),(.1,.25),(.25,.5),(.5,math.inf)]:
    items=[n for gap,n in margins.values() if lo<=gap<hi]
    print(lo,hi,len(items),sum(n>0 for n in items),sum(items),file=sys.stderr)
print(sorted((i,p,v) for (i,p),v in margins.items() if v[1]),file=sys.stderr)
