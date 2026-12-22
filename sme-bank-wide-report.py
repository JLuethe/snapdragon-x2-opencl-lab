import sys
import csv
from collections import defaultdict
from statistics import median
from pathlib import Path

d=Path(sys.argv[1])/'timed'
if (d/'exit').read_text().strip()!='0':
    raise ValueError('incomplete run')
pending={(fmt,m,n,p) for fmt in ('q4_K','q5_K','q6_K') for m in (1024,4096) for n in (64,96) for p in range(6)}
rows=defaultdict(list)
with (d/'out').open() as f:
    for r in csv.DictReader(f):
        key=(r['format'],int(r['m']),int(r['n']))
        pending.remove((*key,int(r['pair'])))
        if int(r['threads'])!=4 or int(r['k'])!=4096 or int(r['changed']):
            raise ValueError('incorrect graph')
        rows[key].append(float(r['stock_us'])/float(r['candidate_us']))
if pending:
    raise ValueError('missing comparisons')
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('format m n median_ratio wins'.split())
for k,v in sorted(rows.items()):
    out.writerow([*k,round(median(v),4),sum(x>1 for x in v)])
