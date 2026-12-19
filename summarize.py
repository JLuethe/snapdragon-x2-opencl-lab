"""Summarize test-backend-ops CSV including error messages prefixed to CSV rows."""
import collections
import csv
import re
import sys

counts = collections.defaultdict(collections.Counter)
with open(sys.argv[1]) as source:
    for line in source:
        start = line.find('"OpenCL')
        if start == -1:
            continue
        _, op, params, mode, supported, error, _ = next(csv.reader([line[start:]]))
        match = re.search(r'(?:type_a|type_K|type)=([^,]+)', params)
        if match:
            dtype = match[1]
        elif op == 'ARGSORT' and 'top_k=' in params:
            dtype = 'top_k'
        else:
            raise ValueError(params)
        if mode != 'test':
            raise ValueError(mode)
        result = 'unsupported' if error == 'not supported' else ('fail' if error or supported != '1' else 'pass')
        counts[op, dtype][result] += 1
if not counts:
    sys.exit('No OpenCL operation rows')
print('operation,type,pass,fail,unsupported')
for (op, dtype), totals in sorted(counts.items()):
    print(op, dtype, totals['pass'], totals['fail'], totals['unsupported'], sep=',')
