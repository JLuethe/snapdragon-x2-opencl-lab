"""Check both executed branches and summarize paired width-one graph timings."""
import csv
from pathlib import Path
from statistics import median
import sys

root=Path(sys.argv[1])
shapes=[(256,1536),(512,2048),(1536,1536),(8960,1536),(1536,8960)]
for label in ('check','timing'):
    d=root/label
    assert (d/'exit').read_text().strip()=='0'
    data=list(csv.DictReader((d/'out').read_text().splitlines()))
    trace=(d/'log').read_text()
    assert trace.count('decode,')==(1360 if label=='check' else 0)
    assert len(data)==80
    for m,k in shapes:
        if label=='check':
            assert trace.count(f'decode,{m//16},{k}\n')==272
        rows=[r for r in data if (int(r['m']),int(r['k']))==(m,k)]
        assert [int(r['pair']) for r in rows]==list(range(16))
        assert all(r['n']=='1' and r['changed']=='0' and float(r['nmse'])==0 for r in rows)
        if label=='timing':
            a,b=([float(r[name]) for r in rows] for name in ('packed_us','decode_us'))
            ratios=[100*(x/y-1) for x,y in zip(a,b)]
            print(m,k,median(a),median(b),median(ratios),min(ratios),max(ratios))
