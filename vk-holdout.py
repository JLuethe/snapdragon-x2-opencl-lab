"""Retrospective Vulkan precision split. No new device dispatch."""
import csv
import math
from pathlib import Path
import sys

modes=['ordinary','first100','attn100','ffn100','hundred','full32-hundred']
data={k:{} for k in modes}
with Path('results/precision/observations.csv').open() as f:
    for r in csv.DictReader(f):
        mode=r['experiment']
        if mode not in data:
            continue
        i=int(r['id'])
        assert i not in data[mode] and r['mask']==r['seen']
        e=max(float(r[k]) for k in ('pp_nmse','next_nmse'))
        assert math.isfinite(e)
        data[mode][i]=(int(r['n']),e,int(r['pp_match'])+int(r['next_match'])==2)
for i in range(100):
    assert len({v[i][0] for v in data.values()})==1

def good(mode,i):
    _,e,both=data[mode][i]
    return e<.001 and both

# Select among scoped FP32 requests. Prefer fewer requested projection families on ties.
train=range(60)
choice=max(modes[:5],key=lambda m:sum(good(m,i) for i in train))
print('selected',choice,file=sys.stderr)
writer=csv.writer(sys.stdout,lineterminator='\n')
writer.writerow('id cohort failing_modes error_rank_order worst_nmse selected_pass'.split())
for i in range(100):
    order=sorted(modes,key=lambda m:-data[m][i][1])
    writer.writerow([i,'fit' if i<60 else 'test',' '.join(m for m in modes if not good(m,i)),
                     ' '.join(order),data[order[0]][i][1],int(good(choice,i))])
for group in (train,range(60,100)):
    for m in modes:
        print(m,sum(good(m,i) for i in group),file=sys.stderr)
    for a,b in [('attn100','ffn100'),('attn100','hundred'),('ffn100','hundred')]:
        print(a,b,'both fail',sum(not good(a,i) and not good(b,i) for i in group),file=sys.stderr)
