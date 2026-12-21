"""Extract only QKV graph metadata. Never include model paths or buffer addresses."""
import csv
from pathlib import Path
import sys

d=Path(sys.argv[1])
assert (d/'exit').read_text().strip()=='0'
log=(d/'log').read_text()
assert log.count('loaded OpenCL backend')==1 and 'fusion-audit-bin/libggml-opencl.so' in log
rows=[r.split(',')[1:] for r in log.splitlines() if r.startswith('qkv,')]
assert len(rows)==4*14*3
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('graph node weight type local_producer op rms_gain width columns same_as_q'.split())
for i in range(0,len(rows),3):
    q,v,k=rows[i:i+3]
    assert int(q[0])+1==int(k[0])==int(v[0])
    for row,kind in zip((q,v,k),'qvk'):
        assert row[2]==f'blk.{2+(i//3)%14}.attn_{kind}.weight'
        assert row[3]=='q4_0' and row[5:9]==['MUL','1','2048','64']
        w.writerow(row)
with (d/'out').open() as f:
    scores=list(csv.DictReader(f))
assert len(scores)==4 and all(max(float(r[x]) for x in ('pp_nmse','next_nmse'))<.001 and
    r['pp_top_match']==r['next_top_match']=='1' for r in scores)
