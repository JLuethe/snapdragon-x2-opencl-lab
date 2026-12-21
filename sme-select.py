"""Fit a conservative Q4_K shape policy on three matrices, hold out two."""
import csv
from collections import defaultdict
from statistics import median
import sys

data=defaultdict(list)
for r in csv.DictReader(open('results/sme-shapes.csv')):
    shape=tuple(int(r[k]) for k in ('m','k','n'))
    assert float(r['nmse'])<1e-9
    data[shape].append((float(r['packed_us']),float(r['plain_panel_us']),int(r['changed'])))
assert len(data)==20 and all(len(v)==4 for v in data.values())
def train(shape):
    return shape[:2] in ((256,1536),(1536,1536),(8960,1536))
def ratio(shape):
    return median(v/u for u,v,_ in data[shape])
# Require a 10% throughput win and exact output on every training matrix of that width.
allowed=set()
for n in (32,64,128):
    cohort=[key for key in data if train(key) and key[2]==n]
    if len(cohort)==3 and all(ratio(key)<1/1.1 and not any(row[2] for row in data[key]) for key in cohort):
        allowed.add(n)
w=csv.writer(sys.stdout,lineterminator='\n')
w.writerow('m k n split selected median_ratio packed_weight_bytes panel_weight_bytes packed_activation_bytes panel_activation_bytes'.split())
for key in data:
    m,k,n=key
    weight=m*k//256*144
    activation=n*k//256*292
    w.writerow([m,k,n,'fit' if train(key) else 'test','panel' if n in allowed else 'repack',
                round(ratio(key),4),weight*max(1,n//4),weight*(n//32) if n>1 else '',
                activation*(m//8),activation*(m//32) if n>1 else ''])
