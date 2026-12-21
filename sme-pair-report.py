"""Require complete, exact paired graph comparisons with actual stripe dispatch."""
import csv
from pathlib import Path
import statistics
import sys


def read(root,case,pairs,traces):
    folder=root/case
    if (folder/'exit').read_text().strip()!='0':
        raise ValueError('failed run')
    log=(folder/'log').read_text().splitlines()
    with (folder/'out').open() as f:
        rows=list(csv.DictReader(f))
    if len(rows)!=pairs or sum(s.startswith('stripe,') for s in log)!=traces:
        raise ValueError('missing samples')
    if any(int(r['changed']) or float(r['nmse'])!=0 for r in rows):
        raise ValueError('output mismatch')
    return rows


if __name__=='__main__':
    root=Path(sys.argv[1])
    for case,n,count in [('check',80,75),('oracle',80,75),('edge-test',160,60)]:
        read(root,case,n,count)
    data={}
    for r in read(root,'pair-run',120,270):
        key=tuple(int(r[k]) for k in ('m','k','n'))
        a,b=float(r['stripe_us']),float(r['pair_us'])
        group=data.setdefault(key,[])
        if int(r['pair'])!=len(group) or not 0<a<9e7 or not 0<b<9e7:
            raise ValueError('invalid pair')
        group.append(100*(a/b-1))
    if len(data)!=15 or any(len(g)!=8 for g in data.values()):
        raise ValueError('missing shape')
    w=csv.writer(sys.stdout,lineterminator='\n')
    w.writerow('m k n min_pct median_pct max_pct'.split())
    for key,g in data.items():
        w.writerow([*key,*(round(f(g),3) for f in (min,statistics.median,max))])
