import csv
from pathlib import Path
from statistics import median
import sys
d=Path(sys.argv[1])
ref=(d/'a-stock/out').read_bytes()
if len(ref)!=160*12*256*4:
    raise ValueError('logits')
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('round tokens step stock_us sme_us'.split())
for r in ('a','b'):
    groups=[]
    for mode in ('stock','sme'):
        path=d/f'{r}-{mode}'
        if (path/'exit').read_text().strip()!='0' or (path/'out').read_bytes()!=ref:
            raise ValueError('run mismatch')
        log=(path/'log').read_text().splitlines()
        if mode=='stock':
            if sum('repack tensor' in l and 'iq4_nl' in l for l in log)!=2:
                raise ValueError('stock dispatch')
        elif any(l.startswith('native_nl ') for l in log):
            if sum(l.startswith('native_nl ') for l in log)!=48 or sum('repack tensor' in l and 'iq4_nl' in l for l in log)!=2:
                raise ValueError('native dispatch')
        elif sum(l.startswith('reuse_nl') for l in log)!=48:
            raise ValueError('IQ dispatch')
        data={}
        for line in log:
            if line.startswith('sample,'):
                _,n,i,t=line.split(',')
                key=int(n),int(i)
                if key in data or not 0<float(t)<1e7:
                    raise ValueError(line)
                data[key]=float(t)
        if set(data)!={(n,i) for n in (64,96) for i in range(12)}:
            raise ValueError('incomplete')
        groups.append(data)
    for n in (64,96):
        for i in range(12):
            out.writerow([r,n,i,*(g[n,i] for g in groups)])
        a,b=[[g[n,i] for i in range(2,12)] for g in groups]
        print(r,n,round(median(a)/median(b),4),round(sum(a)/sum(b),4),file=sys.stderr)
