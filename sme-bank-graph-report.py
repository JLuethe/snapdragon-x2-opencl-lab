"""Validate graph coverage and report paired natural-layout timing medians."""
from collections import Counter, defaultdict
import csv
from pathlib import Path
from statistics import median
import sys

d=Path(sys.argv[1])
formats={'q4_K':12,'q5_K':13,'q6_K':14}
grid={(f,t,40 if n==31 else 96,k,n,p) for f in formats for t in (1,3)
      for k in (256,1024,4096,4352) for n in (1,31,32,64,96) for p in range(6)}
if sys.argv[2:]==["packed"]:
    grid={row for row in grid if row[3]<=4096 and row[4]>=32}
selected=None
if sys.argv[2:]==['select']:
    with open('results/bank-training.csv') as f:
        selected={(r['format'],*(int(r[k]) for k in ('threads','m','k','n'))) for r in csv.DictReader(f)
                  if int(r['wins'])==6 and float(r['median_ratio'])>1.05}
wanted=Counter()
ratios=defaultdict(list)
for label in ('oracle','timed'):
    src=d/label
    if (src/'exit').read_text().strip()!='0':
        raise ValueError('graph failed')
    pending=grid.copy()
    with (src/'out').open() as stream:
        for r in csv.DictReader(stream):
            f=r['format']
            t,m,k,n,p=(int(r[key]) for key in ('threads','m','k','n','pair'))
            pending.remove((f,t,m,k,n,p))
            if int(r['changed']):
                raise ValueError('numerical failure')
            if selected is not None and (f,t,m,k,n) not in selected:
                continue
            if k<=4096 and m%32==0 and n%32==0:
                if label=='oracle' and p==0:
                    wanted[f'x2_panel {formats[f]} {m} {n} {k}']+=7
                if label=='timed':
                    ratios[f,t,m,k,n].append(float(r['stock_us'])/float(r['candidate_us']))
    if pending:
        raise ValueError('incomplete graph')
actual=Counter(x for x in (d/'oracle/log').read_text().splitlines() if x.startswith('x2_panel '))
if wanted!=actual:
    raise ValueError('dispatch mismatch')
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('format threads m k n median_ratio wins'.split())
for key,v in sorted(ratios.items()):
    out.writerow([*key,round(median(v),4),sum(x>1 for x in v)])
