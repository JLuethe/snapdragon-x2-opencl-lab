"""Compare Cascade V2a projection metadata with the archived Q4_K_M conversion."""
from collections import Counter
import csv
import json
from math import prod
from pathlib import Path
import re
import sys

from gguf import GGUFReader, GGMLQuantizationType, GGML_QUANT_SIZES


def original(log, summary):
    marker = "to 'models/cascade-3-Q4_K_M.gguf.partial.gguf' as Q4_K_M"
    end = 'models/cascade-3-Q4_K_M.gguf 401 tensors, metadata OK'
    if log.count(marker) != 1 or end not in log.split(marker)[1]:
        raise ValueError('missing or ambiguous conversion')
    rows = {}
    for line in log.split(marker)[1].split(end)[0].splitlines():
        match = re.match(r'^\[\s*(\d+)/ 401\] (\S+)\s+- \[([\d, ]+)\], type =\s+(\w+), (?:converting to\s+(\w+) )?size =',line)
        if not match:
            continue
        i, name, shape, source, converted = match.groups()
        if int(i) != len(rows)+1 or name in rows:
            raise ValueError('duplicate or out-of-order record')
        dims = tuple(map(int,shape.split(',')))
        kind = (converted or source).upper()
        block, size = GGML_QUANT_SIZES[GGMLQuantizationType[kind]]
        if len(dims)!=4 or dims[0]%block:
            raise ValueError(name)
        rows[name] = (dims, kind, prod(dims)//block*size)
    counts = Counter(kind for _,kind,_ in rows.values())
    experts = Counter(kind for n,(_,kind,_) in rows.items() if n.endswith('_exps.weight'))
    if (len(rows)!=summary['tensor_count'] or counts!=summary['formats']
            or experts!=summary['expert_formats']
            or sum(prod(dims) for dims,_,_ in rows.values())!=summary['parameters']
            or sum(size for _,_,size in rows.values())!=24507234048):
        raise ValueError('conversion disagrees with archived inventory or benchmark')
    return rows


def compare(rows, model, measurements):
    reader = GGUFReader(model)
    if len(reader.tensors)!=len(rows) or {t.name for t in reader.tensors}!=set(rows):
        raise ValueError('tensor inventory mismatch')
    result=[]
    types={t.name:t.tensor_type.name for t in reader.tensors}
    transitions=Counter()
    for t in reader.tensors:
        dims, old, size = rows[t.name]
        shape = tuple(map(int,t.shape))
        if shape+(1,)*(4-len(shape))!=dims:
            raise ValueError(t.name)
        new = t.tensor_type.name
        transitions[old,new]+=1
        result.append((t.name,*dims,old,new,size,t.n_bytes))
    print(dict(sorted(transitions.items())),file=sys.stderr)
    measured=set()
    for row in measurements:
        name = row['matrix']
        k,m = int(row['k']),int(row['rows'])
        n = int(row['columns'])
        if (row['model']!='Cascade-V2a' or rows[name][0]!=(k,m,1,1)
                or row['format'].upper()!=types[name]
                or (name,n) in measured):
            raise ValueError('projection mismatch')
        measured.add((name,n))
    if measured!={(name,n) for name in ('blk.0.ssm_out.weight','blk.3.ffn_up_shexp.weight') for n in (1,16,64)}:
        raise ValueError('incomplete projections')
    return result


if __name__ == '__main__':
    log, summary, model = map(Path,sys.argv[1:])
    rows = original(log.read_text(errors="surrogateescape"),json.loads(summary.read_text()))
    with open('results/precision/cascade-v2a.csv') as f:
        result = compare(rows,model,csv.DictReader(f))
    writer=csv.writer(sys.stdout,lineterminator='\n')
    writer.writerow('tensor k rows planes batches q4km_format v2a_format q4km_bytes v2a_bytes'.split())
    writer.writerows(result)
