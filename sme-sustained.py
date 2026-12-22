"""Check paired dispatch and compare first/last quartiles of repeated graphs."""
import csv
from collections import Counter
from pathlib import Path
from statistics import median
import sys
d=Path(sys.argv[1])/'timed'
if (d/'exit').read_text().strip()!='0':
    raise ValueError('failed graph')
counts=Counter(l for l in (d/'log').read_text().splitlines() if l.startswith('x2_panel '))
if counts!={f'x2_panel {t} 4096 96 4096':385 for t in (12,13,14)}:
    raise ValueError('wrong dispatch')
data={f'q{i}_K':[] for i in (4,5,6)}
with (d/'out').open() as f:
    for row in csv.DictReader(f):
        values=data[row['format']]
        if [int(row[k]) for k in ('threads','m','k','n','pair','changed')]!=[4,4096,4096,96,len(values),0]:
            raise ValueError(row)
        a,b=float(row['stock_us']),float(row['candidate_us'])
        if not 0<a<1e6 or not 0<b<1e6:
            raise ValueError(row)
        values.append((a,b))
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('format quartile stock_median_us sme_median_us median_ratio aggregate_ratio wins'.split())
for fmt,seq in data.items():
    if len(seq)!=384:
        raise ValueError(fmt)
    for i,v in enumerate([seq]+[seq[j:j+96] for j in range(0,384,96)]):
        a,b=zip(*v)
        w.writerow([fmt,i or 'all',median(a),median(b),round(median(x/y for x,y in v),4),
                    round(sum(a)/sum(b),4),sum(x>y for x,y in v)])
