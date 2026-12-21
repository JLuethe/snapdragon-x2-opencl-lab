"""Verify repacked dispatch, CPU references and four pairs per core group."""
import csv
import json
import re
import statistics
from collections import defaultdict
from pathlib import Path
import sys

root=Path(sys.argv[1])
def read(d):
    assert (d/'exit').read_text().strip()=='0'
    log=(d/'log').read_text()
    peak=float(re.search(r'Sampled peak ([\d.]+)',log)[1])
    return (d/'out').read_text(),log,peak

paired=sys.argv[2:]==['--paired']
text,trace,peak=read(root/('oracle' if paired else 'check'))
graphs=defaultdict(list)
for row in csv.DictReader(text.splitlines()):
    m,k,n=[int(row[x]) for x in ('m','k','n')]
    assert row['changed']=='0' and float(row['nmse'])==0
    graphs[m,k,n].append(float(row['packed_us'])/float(row['stripe_us']))
assert len(graphs)==20 and all(len(x)==4 for x in graphs.values())
assert trace.count('stripe,')==75
for (m,k,n),values in graphs.items():
    expected=0 if n==1 else 5
    assert trace.count(f'stripe,{m},{k},{n}\n')==expected
    if n!=1:
        assert statistics.median(values)>0 if paired else statistics.median(values)>1.1
print('prompt graph speed ratios',sorted(round(statistics.median(vals),3) for (_,_,n),vals in graphs.items() if n>1),file=sys.stderr)

out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('cores cap pair mode pp128 tg8 peak_c'.split())
runs=[(root,'0-3',380),(root/'performance','6-9',340)]
dispatches,vocab,size=498,151936,1111370240
if paired:
    runs=runs[1:]
    assert (root/'performance/verified-pair').is_file()
elif len(sys.argv)==3:
    fixture=Path(sys.argv[2])
    read(fixture/'convert')
    runs=[(fixture/'performance','6-9',340)]
    dispatches,vocab,size=282,128256,799862912
for path,cores,cap in runs:
    assert (path/'verified').is_file()
    a,b=[path/('gate-'+t) for t in ('stock','stripe')]
    x,y=[read(d) for d in (a,b)]
    assert x[0]==y[0] and x[0].count('done')==3
    assert not x[1].count('stripe,') and y[1].count('stripe,')==dispatches
    logits=(a/'logits').read_bytes()
    assert len(logits)==24*vocab*4 and logits==(b/'logits').read_bytes()
    vals=defaultdict(list)
    for pair in range(4):
        for mode in ('stock','stripe'):
            text,_,peak=read(path/f'q-{mode}-{pair}')
            rows=json.loads(text)
            assert len(rows)==2
            rates=[]
            for row,(pp,tg) in zip(rows,[(128,0),(0,8)]):
                assert row['repack'] and row['n_threads']==4 and row['build_commit']=='59b7165'
                assert row['backends']=='CPU' and (row['n_prompt'],row['n_gen'])==(pp,tg)
                assert row['type_k']==row['type_v']=='f16' and row['model_size']==size and row['n_gpu_layers']==0
                assert row['n_batch']==row['n_ubatch']==128
                rates.append(row['avg_ts'])
            vals[mode].append(rates)
            out.writerow([cores,cap,pair,mode,*rates,peak])
    for j in (0,1):
        a,b=[[v[j] for v in vals[m]] for m in ('stock','stripe')]
        changes=[100*(y/x-1) for x,y in zip(a,b)]
        print(cores,j,statistics.median(a),statistics.median(b),statistics.median(changes),
              min(changes),max(changes),file=sys.stderr)
