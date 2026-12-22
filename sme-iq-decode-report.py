"""Compare both independent generations including each context's entire prompt."""
import csv
from hashlib import sha256
from pathlib import Path
from statistics import median
from struct import iter_unpack
import sys

d=Path(sys.argv[1])
data={}
for mode in ('stock','sme'):
    p=d/((sys.argv[2] if len(sys.argv)>2 else 'a')+'-'+mode)
    if (p/'exit').read_text().strip()!='0':
        raise ValueError(mode)
    lines=(p/'log').read_text().splitlines()
    if mode=='sme' and any(l.startswith('native_nl ') for l in lines):
        if sum(l.startswith('native_nl ') for l in lines)!=4 or sum('repack tensor' in l and 'iq4_nl' in l for l in lines)!=2:
            raise ValueError('native dispatch')
    elif mode=='sme' and (sum(l.startswith('nl_decode ') for l in lines)!=512 or
                        sum(l.startswith('reuse_nl ') for l in lines)!=4):
        raise ValueError('dispatch mismatch')
    raw=(p/'out').read_bytes()
    if len(raw)!=416*256*4:
        raise ValueError('logit count')
    keys=[(n,i) for n in (64,96) for i in range(129)]
    def collect(tag,convert):
        rows=[l.split(',') for l in lines if l.startswith(tag+',')]
        if [(int(n),int(i)) for _,n,i,_ in rows]!=keys:
            raise ValueError(tag)
        return [convert(v) for _,_,_,v in rows]
    tokens=collect('next',int)
    times=collect('sample',float)
    if any(not 0<t<1e7 for t in times):
        raise ValueError('timing')
    logits=list(iter_unpack('<256f',raw))
    start=0
    for (n,i),token in zip(keys,tokens):
        start+=1 if i else n
        row=logits[start-1]
        if token!=max(range(256),key=row.__getitem__):
            raise ValueError('greedy mismatch')
    data[mode]=raw,tokens,times
ref,a,t=data['stock']
other,b,u=data['sme']
if ref!=other or a!=b:
    raise ValueError('output mismatch')
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow('prompt steps stock_median_us candidate_median_us stock_total_us candidate_total_us logit_hash_both'.split())
for n,j in [(64,1),(96,130)]:
    x=t[j:j+128]
    y=u[j:j+128]
    out.writerow([n,len(x),median(x),median(y),round(sum(x),3),round(sum(y),3),sha256(ref).hexdigest()])
