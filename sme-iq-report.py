"""Compare one streaming scope per superblock to eight scopes with the same math."""
import csv
from pathlib import Path
from statistics import median
import sys

d = Path(sys.argv[1])
assert (d/'exit').read_text().strip()=='0'
rows = list(csv.DictReader((d/'out').read_text().splitlines()))
assert len(rows)==48
for fmt in ('IQ4_NL','IQ4_XS'):
    for k in (256,1536,2048,4096):
        group = [r for r in rows if r['format']==fmt and int(r['k'])==k]
        assert [int(r['pair']) for r in group]==list(range(6))
        assert all(int(r['batch_changed'])==int(r['serial_changed'])==0 for r in group)
        ratios = [float(r['serial_us'])/float(r['batch_us']) for r in group]
        prior = [float(r['prior_us'])/float(r['batch_us']) for r in group]
        print(fmt,k,*(round(x,3) for x in [median(ratios),min(ratios),max(ratios),median(prior)]),
              sum(int(r['prior_changed']) for r in group))
