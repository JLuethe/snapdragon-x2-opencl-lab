"""Summarize guarded profiles, preserving separate one-time and worker measurements."""
from collections import defaultdict
import csv
import json
from pathlib import Path
import statistics
import sys

root=Path(sys.argv[1])
out=csv.writer(sys.stdout,lineterminator="\n")
out.writerow("model phase format m n k weight_bytes calls sum_ms tile_use sme_weight_reads".split())
for model in ("q","l"):
    d=root/("profile-"+model)
    assert (d/"exit").read_text().strip()=="0"
    rows=defaultdict(list)
    for line in (d/"log").read_text().splitlines():
        if line.startswith("prof,"):
            _,phase,name,fmt,m,n,k,size,ns=line.split(",")
            rows[phase,fmt,int(m),int(n),int(k),int(size)].append(int(ns))
    for key,vals in sorted(rows.items()):
        phase,fmt,m,n,k,size=key
        fill=m*n/(((m+31)//32)*((n+31)//32)*1024) if n else ""
        reads=size*(n//32) if n and fmt in ("q4_K","iq4_xs") and not(m%32 or n%32 or k%256) else ""
        out.writerow([model,*key,len(vals),sum(vals)/1e6,fill,reads])
    print(model,sum(sum(v) for key,v in rows.items() if key[0]=="pack")/1e6,file=sys.stderr)
for phase,count in (("n_prompt",128),("n_gen",8)):
    rates=[]
    for mode in ("stock","sme"):
        series=[]
        for pair in range(4):
            d=root/f"pp-{mode}-{pair}"
            assert (d/"exit").read_text().strip()=="0"
            r,=[x for x in json.loads((d/"out").read_text()) if x[phase]==count]
            assert r["repack"]==(mode=="stock") and r["n_threads"]==4 and r["build_commit"]=="59b7165"
            series.append(r["avg_ts"])
        rates.append(series)
        print(phase,mode,series,statistics.median(series),file=sys.stderr)
    changes=[100*(b/a-1) for a,b in zip(*rates)]
    print(changes,statistics.median(changes),file=sys.stderr)
