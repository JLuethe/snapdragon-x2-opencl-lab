"""Validate complete paired traces, keeping numerical misses visible."""
import csv
import math
from pathlib import Path


def summarize(path, tokens):
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    expected = [('cpu', i) for i in range(1, 9)] + [('device', i) for i in range(9)]
    if [(r['source'], int(r['step'])) for r in rows] != expected:
        raise ValueError(f'{path}: incomplete or unordered steps')
    for row in rows:
        if int(row['tokens']) != tokens or row['top_match'] not in ('0', '1'):
            raise ValueError(f'{path}: invalid prompt length or token comparison')
        for key in ('nmse', 'shift', 'centered', 'tv'):
            value = float(row[key])
            if not math.isfinite(value) or (key != 'shift' and value < 0):
                raise ValueError(f'{path}: invalid {key}')
        if float(row['tv']) > 1:
            raise ValueError(f'{path}: invalid probability distance')
    control, device = rows[:8], rows[8:]
    misses = [int(r['step']) for r in device if float(r['nmse']) >= .001]
    matches = sum(int(r['top_match']) for r in device)
    peak = max(float(r['nmse']) for r in control)
    print(f'{path.stem} CPU peak {peak:g}, device misses {misses}, top matches {matches}/9')
    return peak < .001 and not misses


if __name__ == '__main__':
    root = Path(__file__).resolve().parent / 'results' / 'handoff'
    results = [summarize(root / f'{mode}.csv', n)
               for mode, n in [('htp', 16384), ('guard', 2048), ('tile48', 2048)]]
    raise SystemExit(0 if all(results) else 1)
