"""Report only the tested tail shapes with exactly matching outputs."""
from collections import Counter,defaultdict
import csv
from pathlib import Path
from statistics import median
import sys

d=Path(sys.argv[1])/'timed'
if (d/'exit').read_text().strip()!='0':
    raise ValueError('failed graph')
types={'q4_K':12,'q5_K':13,'q6_K':14}
keys={(fmt,n) for fmt in types for n in (4,8,16,28,32,36,60,64,96)}
hits=Counter(l for l in (d/'log').read_text().splitlines() if l.startswith('x2_panel '))
if hits!=Counter({f'x2_panel {types[fmt]} 160 {n} 1024':7 for fmt,n in keys}):
    raise ValueError('dispatch error')
rows=defaultdict(list)
with (d/'out').open() as f:
    for r in csv.DictReader(f):
        key=r['format'],int(r['n'])
        if (int(r['threads']),int(r['m']),int(r['k']),int(r['changed']),int(r['pair']))!=(4,160,1024,0,len(rows[key])):
            raise ValueError('invalid result')
        rows[key].append(float(r['stock_us'])/float(r['candidate_us']))
if set(rows)!=keys or any(len(v)!=6 for v in rows.values()):
    raise ValueError('missing samples')
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('format batch median_ratio wins'.split())
for k,v in sorted(rows.items()):
    w.writerow([*k,round(median(v),4),sum(r>1 for r in v)])
