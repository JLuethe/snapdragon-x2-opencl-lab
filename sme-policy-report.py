"""Verify both sides of the paired streaming limit on unseen shapes."""
import csv
from pathlib import Path
from statistics import median
import sys

folder=Path(sys.argv[1])/'held-check'
if (folder/'exit').read_text().strip()!='0':
    raise ValueError('failed graph run')
log=(folder/'log').read_text().splitlines()
with (folder/'out').open() as f:
    rows=list(csv.DictReader(f))
if len(rows)!=96:
    raise ValueError('missing graph results')
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('m k n path min_pct median_pct max_pct'.split())
for m,k in [(384,1024),(768,3072),(1024,4608),(512,4864)]:
    for n in (1,16,32,64,96,128):
        group=[r for r in rows if tuple(int(r[c]) for c in ('m','k','n'))==(m,k,n)]
        if [int(r['pair']) for r in group]!=list(range(4)) or any(int(r['changed']) or float(r['nmse']) for r in group):
            raise ValueError('invalid pair')
        use=n>=32
        pair=n>=64 and k<=4608
        for label,enabled in [('stripe',use),('pair',pair)]:
            if log.count(f'{label},{m},{k},{n}')!=5*int(enabled):
                raise ValueError('dispatch mismatch')
        gains=[100*(float(r['packed_us'])/float(r['stripe_us'])-1) for r in group]
        out.writerow([m,k,n,'pair' if pair else 'stripe' if use else 'stock',
                      *(round(f(gains),2) for f in (min,median,max))])
