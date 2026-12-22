"""Compare reused and transient packing on the same changing IQ4 inputs."""
from pathlib import Path
import csv
import sys
from statistics import median

root=Path(sys.argv[1])
cases={}
for label in ('oracle','paired'):
    d=root/label
    if (d/'exit').read_text().strip()!='0':
        raise ValueError('failed graph')
    with (d/'out').open() as f:
        group={}
        for row in csv.DictReader(f):
            key=(row['format'],)+tuple(int(row[k]) for k in ('threads','m','k','n','pair'))
            if key in group or int(row['changed']):
                raise ValueError('invalid comparison')
            group[key]=float(row['stock_us' if label=='oracle' else 'uncached_us'])/float(row['candidate_us'])
        cases[label]=group
expected={(fmt,t,192,k,n,p) for fmt in ('iq4_xs','iq4_nl') for t in (1,3) for k in (256,1536,2048,4096) for n in (64,96) for p in range(10)}
if any(set(c)!=expected for c in cases.values()):
    raise ValueError('incomplete comparison')
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('format threads m k n min_pct median_pct max_pct'.split())
for key in sorted({k[:-1] for k in expected}):
    v=[100*(cases['paired'][(*key,p)]-1) for p in range(10)]
    w.writerow([*key,*(round(f(v),2) for f in (min,median,max))])

from collections import Counter
d=root/'edges'
if (d/'exit').read_text().strip()!='0':
    raise ValueError('edge test failed')
with (d/'out').open() as f:
    rows=list(csv.DictReader(f))
shapes={(fmt,t,128 if k==1536 else 96,k,n,p) for fmt in ('iq4_nl','iq4_xs')
        for t in (1,3) for k in (256,1536,2048,4096,4352) for n in (32,64,96) for p in range(4)}
actual={(r['format'],*(int(r[x]) for x in ('threads','m','k','n','pair'))) for r in rows}
if actual!=shapes or len(rows)!=len(shapes) or any(int(r['changed']) for r in rows):
    raise ValueError('incomplete or incorrect edge coverage')
trace=Counter(l for l in (d/'log').read_text().splitlines() if l.startswith('reuse_'))
wanted=Counter()
for fmt,t,m,k,n,p in shapes:
    if p==0 and k<=4096 and n>=64 and (m//32)%t==0:
        wanted[f'reuse_{fmt[4:]} {m} {n} {k}']+=5
if trace!=wanted:
    raise ValueError('wrong reuse dispatch')
