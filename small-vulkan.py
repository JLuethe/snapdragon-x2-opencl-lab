"""Bounded correctness gate for both Vulkan modules. Run via scripts/guard.py."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys

root=Path(__file__).resolve().parent
os.chdir(root)
base='a5377922fc65d365f423e58a6999dbbfddbda2bd'
tip='d5e0eb68afd59d5b1270378611f51b24e396de95'
rev={'base':base,'tip':tip}[sys.argv[1]]
folder=Path('.lab/vk35275')/rev
module=(folder/'build/bin/libggml-vulkan.so').resolve(strict=True)
env=dict(os.environ,GGML_BACKEND_PATH=str(module))
bench=Path('.lab/host/bin/llama-bench')
ops=Path('.lab/host/bin/test-backend-ops')
if len(sys.argv)==2:
    dtype=os.getenv('LAB_VK_TYPE','q4_0')
    if dtype not in ('q4_0','q8_0'): raise ValueError(dtype)
    cmd=[ops,'test','-b','Vulkan0','-o','MUL_MAT','-p',f'type_a={dtype},type_b=f32,m=16,n=1,k=256,','--output','csv']
    r=subprocess.run(cmd,env=env,text=True,stdout=subprocess.PIPE,check=True)
    rows=list(csv.DictReader(r.stdout.splitlines()))
    skipped=[x for x in rows if x['supported']=='0' and x['error_message']=='not supported']
    rows=[x for x in rows if x not in skipped]
    if not rows or not all(x['backend_name'].startswith('Vulkan') and x['supported']=='1'
                           and not x['error_message'] for x in rows):
        print(r.stdout[-1200:],file=sys.stderr)
        raise RuntimeError('missing or unsuccessful Vulkan results')
    print(json.dumps(dict(revision=rev,dtype=dtype,passed=len(rows),unsupported=len(skipped))))
else:
    model=Path(sys.argv[2])
    if model.stat().st_size!=773025920:
        raise ValueError('expected the local Llama 1B control')
    size=int(sys.argv[3])
    if size not in (32,128,512):
        raise ValueError('limited to 32, 128 or 512')
    cmd=[bench,'-m',model,'-t','4','-dev','Vulkan0','-ngl','99','-p',str(size),'-n','0',
         '-r','3','-o','json','-fa','1','-b','512','-ub','512','-v']
    rows=json.loads(subprocess.check_output(cmd,env=env))
    if len(rows)!=1 or rows[0]['n_prompt']!=size or not 'Vulkan0' in rows[0]['devices']:
        raise RuntimeError('Vulkan placement check failed')
    print(json.dumps(dict(revision=rev,size=size,samples=rows[0]['samples_ts'])))
