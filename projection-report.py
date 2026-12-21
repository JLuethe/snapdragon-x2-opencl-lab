"""Summarize isolated timings. Require identical case order and precision errors."""
import csv,sys,statistics
from pathlib import Path
d=Path('results/precision')
def rows(filename):return list(csv.DictReader((d/filename).open()))
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('model,matrix,columns,cpu_us,vulkan_us,fp32_us,opencl_us,lowest_median'.split(','))
for name in ('qwen','cascade'):
    tables=[rows(name+'.csv')]+[rows('median-'+mode+'-'+name+'.csv') for mode in ['vk','fp','cl']]
    assert all(len(t)==6 for t in tables)
    for base,*cases in zip(*tables):
        for r in cases:
            assert all(base[k]==r[k] for k in ('model','matrix','format','k','rows','columns'))
            assert float(r['nmse'])<.001
        assert cases[0]['nmse']==base['default_nmse'] and cases[1]['nmse']==base['fp32_nmse']
        times=[statistics.median(float(r['cpu_us']) for r in cases)]+[float(r['gpu_us']) for r in cases]
        assert min(times)>0
        w.writerow([base['model'],base['matrix'],base['columns'],*times,['CPU','Vulkan','VulkanFP32','OpenCL'][times.index(min(times))]])
