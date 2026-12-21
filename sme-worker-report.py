"""Inspect matched scheduling rounds. The four worker columns count completed tiles."""
import csv
import math
from pathlib import Path
from statistics import median
import sys

root=Path(sys.argv[1])
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('placement rounds policy median_us p95_us median_gain_pct first_decile_us last_decile_us worker0_mean worker1_mean worker2_mean worker3_mean'.split())
for label in ('mixed','small','large'):
    case=root/label
    if (case/'exit').read_text().strip()!='0':
        raise ValueError('incomplete case')
    with (case/'out').open() as f:
        rows=list(csv.DictReader(f))
    rounds=len(rows)//3
    if rounds not in (1200,15000) or 3*rounds!=len(rows):
        raise ValueError('unexpected round count')
    times=[[],[],[]]
    totals=[[0]*4 for _ in times]
    for j,r in enumerate(rows):
        i,p=divmod(j,3)
        mode=int(r['mode'])
        elapsed=float(r['us'])
        counts=[int(r['tiles'+str(k)]) for k in range(4)]
        if (int(r['round'])!=i or mode!=(i//2+(2-p if i%2 else p))%3 or
            not 0<elapsed<math.inf or sum(counts)!=96 or min(counts)<0):
            raise ValueError('invalid observation')
        times[mode].append(elapsed)
        for k,t in enumerate(counts):
            totals[mode][k]+=t
    for t,name in enumerate(('equal','capacity','dynamic')):
        v=times[t]
        gains=[100*(a/b-1) for a,b in zip(times[0],v)]
        out.writerow([label,rounds,name,round(median(v),3),sorted(v)[95*rounds//100-1],
                      round(median(gains),3),round(median(v[:rounds//10]),3),round(median(v[-rounds//10:]),3),
                      *(round(x/rounds,3) for x in totals[t])])
