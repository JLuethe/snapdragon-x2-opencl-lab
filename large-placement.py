"""Extract final graph placement without machine paths from verbose scheduler logs."""

import re
import sys
from pathlib import Path

node = re.compile(r"node # *(\d+) \(\s*(\w+)\):\s+(\S+).*?\[\s*(\w+)")
for arg in sys.argv[1:]:
    path = Path(arg)
    print(path.stem)
    rows = {}
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("load_tensors:") and (
            "offload" in line or "HTP0 model buffer" in line
        ):
            print(line.strip())
        match = node.match(line)
        if match:
            index, op, name, device = match.groups()
            if int(index) == 0:
                rows.clear()
            if op in {"MUL_MAT", "MUL_MAT_ID", "FLASH_ATTN", "FLASH_ATTN_EXT"}:
                rows[int(index)] = op, name, device
    assert rows
    last_attention = max(
        (i for i, row in rows.items() if row[0].startswith("FLASH_ATTN")), default=-1
    )
    for index, (op, name, device) in sorted(rows.items()):
        if (
            device == "HTP0"
            or index == last_attention
            or re.match(r"ffn_moe_.*-(39|51)$", name)
            and (
                ("qwen" in path.name and name.endswith("-39"))
                or ("cascade" in path.name and name.endswith("-51"))
            )
        ):
            print(index, op, name, device)
