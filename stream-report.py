"""Retain numeric data only, including whole-process hardware event counts."""
from pathlib import Path
import json,csv,re,statistics
out=Path('results/overnight')
with (out/'stream.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['folder','run','cores','a','b','c','bus_events','enabled_ns','running_ns','peak_c'])
    for folder,runs in [('stream','f-repack f-sme g-sme g-repack'),('group','h-sme h-repack i-default i-paired i-grouped j-paired j-default')]:
        p=Path('.lab')/folder
        assert (p/'stock.ids').read_bytes()==(p/'sme.ids').read_bytes()
        obj=list(csv.DictReader((p/'check.csv').open()))
        assert len(obj)==60 and all(float(x['nmse'])<1e-9 for x in obj)
        (out/(folder+'-test.csv')).write_text((p/'check.csv').read_text())
        for label in runs.split():
            x,=json.loads((p/(label+'.json')).read_text())
            assert x['n_prompt']==128 and x['n_threads']==4 and len(x['samples_ts'])==3
            err=(p/(label+'.err')).read_text()
            assert ('x2_panel ' in err)!=x['repack']
            peak=float(re.search(r'Sampled peak ([\d.]+)',err)[1])
            bus=re.search(r'bus_access=(\d+) enabled_ns=(\d+) running_ns=(\d+)',err)
            assert bool(bus)==(label[0] in 'ij')
            w.writerow([folder,label,'6-9' if bus else '0-3',*x['samples_ts'],*(bus.groups() if bus else ['']*3),peak])
