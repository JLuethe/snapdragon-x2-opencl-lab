"""Static source inventory. Include vendor and inactive branches without assuming dispatch."""
from pathlib import Path
from collections import defaultdict
import csv
import re
import sys
root=Path('.lab/q4pack-src/ggml/src/ggml-opencl')
host=defaultdict(list)
for path in root.rglob('*.cpp'):
    for i,line in enumerate(path.read_text().splitlines(),1):
        for name in set(re.findall(r'\b\w+\b',line)):
            host[name].append((str(path.relative_to(root)),i,line))
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow(['source','widths','entry','host_refs'])
for path in sorted((root/'kernels').rglob('*.cl')):
    s=path.read_text()
    widths=set(re.findall(r'#\s*define\s+\w*(?:SIMDWIDTH|SIMDGROUP_WIDTH|SUBGROUP_SIZE|SUB_GROUP_SIZE|SG_SIZE|WARP_SIZE)\w*\s+(\d+)\b',s))
    widths.update(re.findall(r'(?m)^(?!\s*#define).*?REQD_SUBGROUP_SIZE_(\d+)',s))
    if not widths:
        continue
    for name in sorted(set(re.findall(r'\b(?:__kernel|kernel)\s+void\s+(\w+)',s)) or {'template'}):
        refs=set()
        aliases={name,name.removeprefix('flash_attn_')}
        for _,_,decl in host[name]:
            match=re.search(r'(\w+)\s*=\s*clCreateKernel',decl)
            if match and '"'+name+'"' in decl:
                aliases.add(match[1])
        for file,i,line in (ref for alias in aliases for ref in host[alias]):
            if 'clCreateKernel' not in line:
                refs.add(f'{file}:{i}')
        if not refs:
            for file,i,line in host[path.stem]:
                if path.name in line:
                    refs.add(f'loader {file}:{i}')
        out.writerow([path.name,' '.join(sorted(widths,key=int)),name,' '.join(sorted(refs)) or 'unresolved'])
