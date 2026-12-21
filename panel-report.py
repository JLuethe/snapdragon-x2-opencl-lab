"""Export numeric records only after placement and accuracy checks."""
import csv,json,re,statistics
from pathlib import Path
d=Path('.lab')
out=Path('results/overnight')
def peak(f):
    return float(re.search(r'Sampled peak ([\d.]+)',f.read_text())[1])
rows=[]
for folder,runs in [('panel','c-stock c-sme d-sme d-stock e-repack'),('pair','a-sme b-sme')]:
    p=d/folder
    ids=(p/'stock.ids').read_text()
    assert ids==(p/'sme.ids').read_text() and len(ids.split())==10
    assert 'x2_panel ' in (p/'sme.log').read_text()
    check=list(csv.DictReader((p/'check.csv').open()))
    assert len(check)==60 and max(float(x['nmse']) for x in check)<1e-9
    (out/(folder+'.csv')).write_text((p/'check.csv').read_text())
    for label in runs.split():
        err=p/(label+'.err')
        x,=json.loads((p/(label+'.json')).read_text())
        assert x['n_prompt']==128 and x['n_threads']==4 and x['build_commit']=='59b7165'
        assert ('x2_panel ' in err.read_text())==label.endswith('sme')
        rows.append([folder,label,128,*x['samples_ts'],peak(err)])
for mode in ('base','tip'):
    r=json.loads((d/(mode+'-new.json')).read_text())
    rows.append(['vulkan',r['revision'],r['size'],*r['samples'],peak(d/(mode+'-new.err'))])
with (out/'paired.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['experiment','mode','tokens','a','b','c','peak_c'])
    w.writerows(rows)
for row in rows: print(row[0],row[1][:10],statistics.median(row[3:6]))
with (out/'tiles.csv').open('w') as f:
    print('mode,type,pad,round,us',file=f)
    for m in ('base','swap','packed'):
        checks=list(csv.DictReader((d/(m+'-q.out')).open()))
        assert len(checks)==6 and all(int(x['changed'])==0 for x in checks)
        for q in ('q4_0','q4_1'):
            lines=[s.split(',',1)[1] for s in (d/(m+'-q.err')).read_text().splitlines() if s.startswith('timing,'+q+',')]
            assert len(lines)==9
            for s in lines: print(m+','+s,file=f)
            print(m,q,statistics.median(float(s.split(',')[-1]) for s in lines))
