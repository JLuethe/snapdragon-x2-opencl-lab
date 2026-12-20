"""Combine X2 timings without ranking incompatible runs."""
import csv
import streaming
from pathlib import Path
from statistics import mean
import math
import sys


def signature(row):
    return tuple(row[k] for k in ('sha256','metric','depth','protocol','phase'))


def winner(rows):
    if len({signature(r) for r in rows})!=1:
        raise ValueError('incompatible benchmark settings')
    eligible=[r for r in rows if r['accuracy']=='pass']
    return max(eligible,key=rate,default=None)


def rate(row):
    values=list(map(float,row['samples'].split()))
    if not values or not all(math.isfinite(v) and v>0 for v in values):
        raise ValueError('invalid throughput')
    return mean(values)


def render(source):
    with source.open() as f:
        rows=list(csv.DictReader(f))
    with Path('results/x2/league.csv').open() as f:
        for r in csv.DictReader(f):
            rows.append(dict(model='Llama 3.2 1B Q4_0',sha256=r['sha256'],backend=r['backend'],
                       revision=r['revision'],metric=r['metric'],depth=r['n_depth'],
                       protocol='Dec 19 · llama-bench',phase='warm',accuracy='unscored',
                       samples=' '.join(r[f'run{i}'] for i in range(1,4))))
    lines=['# Snapdragon X2 timing ledger','',
           'Compare only within a table. Rates are tokens/s. The December 19 group spans different builds.',
           'The throughput tables use separate quality checks. The streaming tables require matching continuations.','']
    for key in sorted({signature(r) for r in rows}):
        group=[r for r in rows if signature(r)==key]
        row=group[0]
        lines.extend([f"## {row['model']} · {key[1]} · depth {key[2]} · {key[3]} · {key[4]}",'',
                      '| Backend | Build | Mean | Samples | Accuracy |','|---|---|---:|---|---|'])
        for r in sorted(group,key=lambda r:r['backend']):
            lines.append(f"| {r['backend']} | {r['revision']} | {rate(r):.2f} | {r['samples']} | {r['accuracy']} |")
        lines.append('')
    if any(source.parent.glob('paired-*.json')):
        lines.append(streaming.render(source.parent))
    return '\n'.join(lines)


def tests():
    row=dict(sha256='x',metric='pp512',depth='0',protocol='bench',phase='warm',samples='1',accuracy='pass')
    bad=dict(row,samples='2',accuracy='failed')
    assert winner([row,bad])==row and winner([bad]) is None
    for change in [dict(phase='cold'),dict(metric='time to first token'),dict(depth='64'),dict(sha256='y')]:
        try:
            winner([row,dict(row,**change)])
        except ValueError:
            continue
        raise AssertionError(change)


if __name__=='__main__':
    tests()
    source=Path(sys.argv[1])
    text=render(source)
    assert text==render(source)
    print(text,end='')
