import csv
from pathlib import Path
from statistics import median
import sys

with Path(sys.argv[1]).open() as f:
    rows=list(csv.DictReader(f))
expected={(q,k,t) for q in (4,5,6) for k in (256,1024,4096) for t in range(6)}
if len(rows)!=len(expected) or {tuple(int(r[x]) for x in ('bits','k','trial')) for r in rows}!=expected:
    raise ValueError('incomplete grid')
if any(int(r['changed']) or float(r['peak']) for r in rows):
    raise ValueError('accuracy failed')
print('bits,k,median_pct,wins')
for q,k in sorted({(q,k) for q,k,t in expected}):
    v=[float(r['fresh_us'])/float(r['reuse_us']) for r in rows if (int(r['bits']),int(r['k']))==(q,k)]
    print(q,k,round(100*(median(v)-1),2),sum(a>1 for a in v),sep=',')
