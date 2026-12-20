"""CPU-only loop-order prototype for a four-head group. Not an OpenCL benchmark."""
from math import exp, fsum
from random import Random

rng = Random(17)
width = 64


def vector():
    return [rng.uniform(-1, 1) for _ in range(width)]


def group(queries, cache, tile):
    # Load one tile, then update all four heads before advancing the key cursor.
    heads = len(queries)
    peak = [-float("inf")] * heads
    sums = [0.] * heads
    acc = [[0.] * width for _ in queries]
    for start in range(0, len(cache), tile):
        for k, v in cache[start:start+tile]:
            for h, q in enumerate(queries):
                score = fsum(a*b for a,b in zip(q,k)) / 8
                new = max(peak[h], score)
                factor, weight = exp(peak[h]-new), exp(score-new)
                peak[h] = new
                sums[h] = sums[h]*factor + weight
                acc[h] = [a*factor + weight*b for a,b in zip(acc[h],v)]
    return [[v/sums[h] for v in row] for h,row in enumerate(acc)]


q = [vector() for _ in range(4)]
cache = [(vector(), vector()) for _ in range(257)]
checks = 0
for n in (1, 63, 64, 65, 127, 128, 129, 257):
    baseline = [group([query], cache[:n], 64)[0] for query in q]
    for tile in (16,32,64,128):
        if group(q,cache[:n],tile) != baseline:
            raise ValueError((n,tile))
        checks += 1
print(f"Four-head host simulation matched independent heads in {checks} cases. Synthetic FP64 data only.")
