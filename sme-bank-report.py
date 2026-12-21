"""Summarize steady-state reuse and count the initial packing cost separately."""
from pathlib import Path
import csv
import math
from statistics import median
import sys

folder=Path(sys.argv[1])
if (folder/'exit').read_text().strip()!='0':
    raise ValueError('incomplete benchmark')
with (folder/'out').open() as f:
    rows=list(csv.DictReader(f))
if len(rows)!=64:
    raise ValueError('wrong sample count')
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('format k bytes pack_us median_fresh_us median_reuse_us low_pct median_pct high_pct'.split())
for fmt in ('Q8_0','IQ4_NL'):
    for k in (256,1536,2048,4096):
        cases=[r for r in rows if r['format']==fmt and int(r['k'])==k]
        if ([int(r['trial']) for r in cases]!=list(range(8)) or any(int(r['changed']) for r in cases)
                or len({(r['bytes'],r['pack_us']) for r in cases})!=1):
            raise ValueError('invalid tile set')
        fresh,reuse=([float(r[key]) for r in cases] for key in ('fresh_us','reuse_us'))
        if not all(0<x<math.inf for x in fresh+reuse):
            raise ValueError('invalid timer')
        delta=[100*(x/y-1) for x,y in zip(fresh,reuse)]
        out.writerow([fmt,k,cases[0]['bytes'],cases[0]['pack_us'],
                      *(round(x,3) for x in (median(fresh),median(reuse),min(delta),median(delta),max(delta)))])
