"""Compare grouped SME compute against multiple persistent bank traversal sizes."""
import csv,statistics
from pathlib import Path
d=Path('.lab/persistent-sweep')
out=Path('results/sme-bank')
out.mkdir(exist_ok=True)
with (out/'summary.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['mode','format','threads','median_us','max_nmse'])
    for label in ['grouped','bank-1','bank-4','bank-16','bank-32','bank-72']:
        raw=list(csv.DictReader((d/(label+'.csv')).open()))
        assert len(raw)==30
        for kind in [2,8,20]:
            for t in [1,2]:
                rows=[r for r in raw if int(r['threads'])==t and int(r['format'])==kind]
                assert [int(r['repeat']) for r in rows]==list(range(5))
                assert all(0<=float(r['nmse'])<1e-10 and float(r['us'])>0 for r in rows)
                w.writerow([label,kind,t,statistics.median(float(r['us']) for r in rows),max(float(r['nmse']) for r in rows)])
rows=list(csv.DictReader((d/'modes.csv').open()))
assert len(rows)==16
cost={}
for row in rows:
    key=int(row['pair']),int(row['streaming'])
    assert key not in cost
    cost[key]=float(row['ns_per_call'])
print('Median streaming and ZA clear overhead (ns)',statistics.median(cost[i,1]-cost[i,0] for i in range(8)))
(out/'modes.csv').write_bytes((d/'modes.csv').read_bytes())
