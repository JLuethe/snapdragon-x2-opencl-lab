"""Export only guarded, complete Vulkan observations. Preserve numerical failures."""
import csv,statistics,json,re
from pathlib import Path
root=Path('.lab/vk-suite')
out=Path('results/precision')
out.mkdir(exist_ok=True)
summary={}
with (out/'observations.csv').open('w') as f:
    writer=csv.writer(f,lineterminator='\n')
    for i,flag in enumerate(sorted(root.glob('*.ok'))):
        label=flag.stem
        log=(root/(label+'.err')).read_text()
        assert 'Vulkan0' in log
        peak=float(re.search(r'Sampled peak ([\d.]+)',log)[1])
        with (root/(label+'.csv')).open() as c:
            rows=list(csv.DictReader(c))
        if not i:writer.writerow(['experiment',*rows[0]])
        for j,r in enumerate(rows):
            assert int(r['id'])==j and r['mask']==r['seen']
            writer.writerow([label,*r.values()])
        def count(k):return sum(int(r[k]) for r in rows)
        errors=[max(float(r['pp_nmse']),float(r['next_nmse'])) for r in rows]
        summary[label]=dict(n=len(rows),pass_both=sum(x<.001 for x in errors),pp_top=count('pp_match'),
                            next_top=count('next_match'),median_max_nmse=statistics.median(errors),worst=max(errors),
                            generation_exact=sum(r['exact']=='1' for r in rows) if all(int(r['exact'])>=0 for r in rows) else None,peak_c=peak)
(out/'summary.json').write_text(json.dumps(summary,indent=2,allow_nan=False)+'\n')
for name in ('ordinary','hundred','full32-hundred'):
    if name in summary:print(name,summary[name])
if all('omit-'+str(i) in summary for i in range(16)):
    with (out/'sensitivity.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['omitted_layer','max_nmse','delta_from_check'])
        for layer in sorted(range(16),key=lambda i:-summary[f'omit-{i}']['worst']):
            loss=summary[f'omit-{layer}']['worst']
            w.writerow([layer,loss,loss-summary['check']['worst']])
    print('passing prefixes',[i for i in range(17) if summary['default' if not i else 'check' if i==16 else f'prefix-{i}']['pass_both']])
