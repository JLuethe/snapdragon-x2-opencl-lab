"""Join host timing records to the four-round control and check archived fence counts."""
import csv
from math import ceil
from pathlib import Path
import sys


def read(path):
    with open(path) as handle:
        return list(csv.DictReader(handle))


def archived(file):
    row, = [r for r in read('results/attention/'+file+'.csv')
            if r['run']=='long' and r['task']=='api'
            and r.get('kernel','lab_attention')=='lab_attention']
    return row


run = archived('runs')
batch = 2048
layers = 16
chunks = [ceil(batch / max(1, 262144 // kv))
          for kv in range(batch, int(run['tokens'])+1, batch)]
slices = layers * sum(chunks)
assert slices == int(archived('events')['launches'])
assert slices + layers * len(chunks) == int(run['finishes'])
print('Slices per layer', chunks, 'total', slices, 'finishes', run['finishes'], file=sys.stderr)

rows = read(sys.argv[1])
lines = Path(sys.argv[2]).read_text(errors='replace').splitlines()
records = [list(map(int, s.split(',')[1:])) for s in lines if s.startswith('sync,')]
assert len(rows) == 4 and len(records) == 20
writer = csv.writer(sys.stdout, lineterminator='\n')
writer.writerow(['round','gpu_ms','call','count','host_ns','pp_nmse','next_nmse','pp_match','next_match'])
for i, row in enumerate(rows):
    assert int(row['round']) == i and row['tokens'] == '64'
    assert row['pp_top_match'] == row['next_top_match'] == '1'
    assert all(0 <= float(row[k]) < .001 for k in ('pp_nmse','next_nmse'))
    for j, name in enumerate(('read','write','wait','finish','enqueue_kernel')):
        slot, count, ns = records[5*i+j]
        assert slot == j and min(count, ns) >= 0
        writer.writerow([i,row['gpu_ms'],name,count,ns,row['pp_nmse'],row['next_nmse'],
                         row['pp_top_match'],row['next_top_match']])
