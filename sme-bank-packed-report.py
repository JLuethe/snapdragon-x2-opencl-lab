"""Compare only the 27 frozen selections against stock CPU_REPACK."""
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median
import sys

root=Path(sys.argv[1])
with (root/'report/out').open() as f:
    selected={(r['format'],r['threads'],r['k'],r['n']) for r in csv.DictReader(f)}
if len(selected)!=27 or (root/'packed/exit').read_text().strip()!='0':
    raise ValueError('incomplete selection')
groups=defaultdict(list)
with (root/'packed/out').open() as f:
    for row in csv.DictReader(f):
        key=tuple(row[x] for x in ('format','threads','k','n'))
        if row['m']!='96' or int(row['pair'])!=len(groups[key]):
            raise ValueError('shape or pair mismatch')
        groups[key].append((float(row['stock_us'])/float(row['candidate_us']),int(row['changed'])))
if len(groups)!=54 or any(len(v)!=6 for v in groups.values()):
    raise ValueError('missing shape')
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('format threads k n median_ratio wins changed scores'.split())
for key in sorted(selected):
    ratios,errors=zip(*groups[key])
    out.writerow([*key,round(median(ratios),4),sum(x>1 for x in ratios),sum(errors),6*96*int(key[-1])])
