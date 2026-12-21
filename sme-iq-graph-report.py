"""Require exact output and confirm dispatched and fallback graph shapes."""
from collections import Counter,defaultdict
import csv
from pathlib import Path
from statistics import median
import sys

folder=Path(sys.argv[1])/'compare'
if (folder/'exit').read_text().strip()!='0':
    raise ValueError('failed graph')
counts=Counter(line for line in (folder/'log').read_text().splitlines() if line.startswith('x2_panel '))
expected=Counter()
groups=defaultdict(list)
with (folder/'out').open() as f:
    for r in csv.DictReader(f):
        fmt=r['format']
        t,m,k,n,p=[int(r[x]) for x in ('threads','m','k','n','pair')]
        if int(r['changed']) or t not in (1,3):
            raise ValueError('incorrect output or worker count')
        selected=m%32==n%32==k%256==0
        key=fmt,t,m,k,n,int(selected)
        if p!=len(groups[key]):
            raise ValueError('missing or duplicate pair')
        groups[key].append(float(r['stock_us'])/float(r['candidate_us']))
        if selected and p==0:
            typ={'iq4_nl':20,'iq4_xs':23}[fmt]
            expected[f'x2_panel {typ} {m} {n} {k}']+=5
if counts!=expected or len(groups)!=70 or any(len(v)!=4 for v in groups.values()):
    raise ValueError('incomplete coverage')
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('format threads m k n selected median_ratio'.split())
for key,v in groups.items():
    out.writerow([*key,round(median(v),4)])
for fmt in ('iq4_nl','iq4_xs'):
    for threads in (1,3):
        gains=[median(v) for key,v in groups.items() if key[:2]==(fmt,threads) and key[-1]]
        print(fmt,threads,len(gains),min(gains),median(gains),max(gains),file=sys.stderr)
