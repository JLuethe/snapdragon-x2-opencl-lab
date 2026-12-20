"""Reconstruct the two interrupted December CPU passes without launching jobs."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
import csv
import json
from pathlib import Path
import statistics

from overnight import jobs

out = Path('results/overnight')
assert len(jobs) == len(set(jobs)) == 82
summary = {}
with (out/'recovery.csv').open('w') as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(['sweep','id','pass','build','threads','microbatch','fa','tokens','status','paired','utc','peak_c','median_pp'])
    for label, folder in [('original','night-original'), ('quota','night')]:
        root = Path('.lab')/folder
        files = sorted(root.glob('run-*.json'))
        records = [json.loads(p.read_text()) for p in files]
        counts = Counter(tuple(r['job']) for r in records)
        assert all(r.get('quota') == (450 if label=='quota' else None) for r in records)
        assert len(set(r['model'] for r in records)) == 1
        times = [p.stat().st_mtime for p in files]
        def utc(t):
            return datetime.fromtimestamp(t,timezone.utc).isoformat(timespec='seconds')
        assert all(tuple(r['job']) == jobs[int(p.stem.split('-')[1])] for p,r in zip(files,records))
        data = {tuple(r['job']):(r,t) for r,t in zip(records,times)}
        durations = defaultdict(list)
        x, temp, speed = [], [], []
        for i,j in enumerate(jobs):
            state = ('missing','saved','duplicate')[min(counts[j],2)]
            paired = counts[j]==counts[(3-j[0],*j[1:])]==1
            extra = []
            if j in data:
                r,t = data[j]
                pp = statistics.median(r['pp'])
                durations[j[-1]].append(sum(j[-1]/v for v in r['pp']))
                x.append((t-times[0])/60)
                temp.append(r['peak'])
                speed.append(pp)
                extra = [utc(t),r['peak'],pp]
            w.writerow([label,i,*j,state,paired,*extra,*(['']*(3-len(extra)))])
        summary[label] = dict(saved=len(records), missing=82-len(counts),
            duplicate_ids=[jobs.index(j) for j,c in counts.items() if c>1],
            pairs=sum(counts[j]==counts[(2,*j[1:])]==1 for j in jobs if j[0]==1),
            last_saved=utc(times[-1]), interrupted_id=next(i for i,j in enumerate(jobs) if not counts[j]),
            interrupted_start=utc((root/'current.json').stat().st_mtime),
            report_time=utc((root/'morning.md').stat().st_mtime),
            rows_at_or_above_80=sum(v>=80 for v in temp),
            max_measured_three_prompt_seconds={n:round(max(ds),2) for n,ds in durations.items()})
        svg = ['<svg xmlns="http://www.w3.org/2000/svg" width="840" height="360">',
               '<rect width="100%" height="100%" fill="white"/>']
        for y,vals,title,cap,color in [(135,temp,'Peak °C',100,'#a43313'),(290,speed,'Prompt tokens/s',2100,'#165a91')]:
            points = ' '.join(f'{70+735*a/x[-1]:.2f},{y-110*b/cap:.2f}' for a,b in zip(x,vals))
            svg.extend([f'<text x="10" y="{y-115}">{title} (0–{cap})</text>',
                        f'<path d="M70 {y-110}V{y}H805" stroke="black" fill="none"/>',
                        f'<polyline points="{points}" stroke="{color}" stroke-width="2" fill="none"/>'])
        svg.append(f'<text x="70" y="330">{label} · minutes after first completion (0–{x[-1]:.1f}) · configurations vary</text></svg>')
        (out/f'{label}.svg').write_text('\n'.join(svg)+'\n')
(out/'recovery.json').write_text(json.dumps(summary,indent=2)+'\n')
short = [j for j in jobs if j[0]==1 and j[2] in (6,8) and j[-1]<=2048]
(out/'paired-order.json').write_text(json.dumps([jobs.index((turn,*j[1:])) for n in (512,2048)
    for turn,group in [(1,short),(2,reversed(short))] for j in group if j[-1]==n])+'\n')
