"""Record a routing example for each operation and device in scheduler traces."""
import re
import sys
from pathlib import Path

for path in map(Path, sys.argv[1:]):
    examples = {}
    for line in path.open(errors='replace'):
        node = re.search(r'node #\s*\d+ \(\s*(MUL_MAT_ID|MUL_MAT|FLASH_ATTN_EXT)\):[^\[]*\[\s*(\w+)\s*\]', line)
        if node:
            if "output.weight" in line:
                examples[node.groups()] = node.group() + " output.weight"
            else:
                examples.setdefault(node.groups(), node.group())
    if not examples:
        raise ValueError(f"No scheduler nodes in {path}")
    print(path.stem)
    for key in sorted(examples):
        print(examples[key])
