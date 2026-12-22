from collections import Counter,defaultdict
import csv
from pathlib import Path
from statistics import median
import sys

d=Path(sys.argv[1])/'sustained'
if (d/'exit').read_text().strip()!='0':
    raise ValueError('failed graph')
data=defaultdict(list)
labels=(d/'log').read_text().splitlines()
native=any(l.startswith('native_nl ') for l in labels)
logged=Counter(l.replace('native_nl ','reuse_nl ') for l in labels if l.startswith(('native_nl ','reuse_')))
packed=any("repack tensor" in l for l in (d/"log").read_text().splitlines())
if native and (not packed or sum("repack tensor" in l for l in labels)!=12):
    raise ValueError("native repacking")
formats=("nl",) if packed else ("xs","nl")
expected={f'reuse_{f} 768 {n} {k}':161 for f in formats for n in (64,96) for k in (1536,2048,4096)}
if logged!=expected:
    raise ValueError('unexpected dispatch')
with (d/'out').open() as stream:
    for r in csv.DictReader(stream):
        key=r['format'],int(r['k']),int(r['n'])
        group=data[key]
        if [int(r[i]) for i in ('threads','m','pair','changed')]!=[3,768,len(group),0]:
            raise ValueError(r)
        a,b=float(r['stock_us']),float(r['candidate_us'])
        if not (0<a<1e6 and 0<b<1e6):
            raise ValueError('bad timing')
        group.append((a,b))
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('format k n median_ratio aggregate_ratio wins first40 last40'.split())
if set(data)!={(f,k,n) for f in ('iq4_'+x for x in formats) for n in (64,96) for k in (1536,2048,4096)}:
    raise ValueError('missing shape')
for key,v in sorted(data.items()):
    if len(v)!=160:
        raise ValueError('incomplete group')
    times=[a/b for a,b in v]
    a,b=map(sum,zip(*v))
    out.writerow([*key,round(median(times),4),round(a/b,4),sum(t>1 for t in times),
                  round(median(times[:40]),4),round(median(times[-40:]),4)])
