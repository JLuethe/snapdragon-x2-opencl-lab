"""Report numerical differences and padding costs, including rejected widths."""
import csv
from statistics import median

with open('results/sme-decode-screen.csv') as f:
    rows=list(csv.DictReader(f))
for n in [1,2,4,8,16,32]:
    cases=[r for r in rows if int(r['n'])==n]
    assert len(cases)==40
    ratios=[]
    for m,k in [(256,1536),(512,2048),(1536,1536),(8960,1536),(1536,8960)]:
        group=[r for r in cases if (int(r['m']),int(r['k']))==(m,k)]
        assert [int(r['pair']) for r in group]==list(range(8))
        ratios.append(median(float(r['padded_us'])/float(r['packed_us']) for r in group))
    print(n,sum(int(r['changed'])>0 for r in cases),max(float(r['nmse']) for r in cases),
          round(min(ratios),3),round(max(ratios),3))
