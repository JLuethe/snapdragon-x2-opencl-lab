"""Preserve the exact controls without exporting local model paths."""
from pathlib import Path
import csv,json,re
p=Path('.lab/kpanel')
ids=(p/'stock.ids').read_text()
assert ids==(p/'sme.ids').read_text() and ids.startswith('ready\n') and ids.endswith('done\n')
assert len(ids.splitlines())==10 and 'x2_panel 12 ' in (p/'sme.log').read_text()
with Path('results/sme-k-model.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['mode','threads','prompt_tokens','rep1','rep2','rep3','avg_ts','peak_c'])
    for mode in ['stock','sme','repack']:
        run,=json.loads((p/f'k-{mode}.json').read_text())
        log=(p/f'k-{mode}.err').read_text()
        assert run['n_threads']==4 and run['n_prompt']==128 and run['n_gen']==0 and len(run['samples_ts'])==3
        assert run['repack']==(mode=='repack') and ('x2_panel 12 ' in log)==(mode=='sme')
        w.writerow([mode,4,128,*run['samples_ts'],run['avg_ts'],re.search(r'Sampled peak ([\d.]+)',log)[1]])
