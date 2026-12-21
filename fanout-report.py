"""Export paired short controls with graph placement and observed reuse."""
import csv,re,statistics
from pathlib import Path
root=Path('.lab/fanout-module/bin')
with Path('results/fanout.csv').open('w') as f:
    w=csv.writer(f,lineterminator='\n')
    w.writerow(['case','fusion','peak_c','consumed','shared','warm_median_ms','pp_nmse','next_nmse'])
    for label in ['seed','museum']:
        if not (root/(label+'-on.err')).exists():continue
        for mode in ['off','on']:
            name=label+'-'+mode
            err=(root/(name+'.err')).read_text()
            assert 'offloaded 15/17' in err
            peak=float(re.search(r'Sampled peak ([\d.]+)',err)[1])
            hits=re.findall(r'^x2 consumed (\d+) (\S+)',err,re.M)
            assert bool(hits)==(mode=='on')
            rows=list(csv.DictReader((root/(name+'.csv')).open()))
            assert len(rows)==4
            for j,r in enumerate(rows):
                assert int(r['round'])==j and int(r['tokens'])==64
                assert r['pp_top_match']==r['next_top_match']=='1'
                assert max(float(r['pp_nmse']),float(r['next_nmse']))<.001
            errors=[(r['pp_nmse'],r['next_nmse']) for r in rows]
            if mode=='off':reference=errors
            assert errors==reference and len(set(errors))==1
            w.writerow([label,mode,peak,len(hits),sum(int(a)>1 for a,b in hits),
                statistics.median(float(r['gpu_ms']) for r in rows[1:]),*errors[0]])
