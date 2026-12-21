"""Join short projection results with a single diagnostic pipeline per request."""
import csv
from pathlib import Path
import sys


def join(rows, log):
    seen = {}
    for line in log.splitlines():
        if not line.startswith("X2_PIPE "):
            continue
        _, kind, k, m, n, fp32, pipeline = line.split(maxsplit=6)
        key = (k,m,n,fp32)
        if key in seen or kind not in ("matrix","vector") or not pipeline.strip():
            raise ValueError("ambiguous dispatch")
        seen[key] = (kind,pipeline)
    result = []
    for row in rows:
        if row["format"] != "q8_0":
            raise ValueError("expected Q8_0")
        shape = tuple(row[x] for x in ("k","rows","columns"))
        for flag in ("0","1"):
            if shape+(flag,) not in seen:
                raise ValueError("missing pipeline")
            kind,pipeline = seen.pop(shape+(flag,))
            result.append([row["model"],row["matrix"],*shape,flag,kind,pipeline,
                           row["fp32_nmse" if flag=="1" else "default_nmse"]])
    if seen or not result:
        raise ValueError("unpaired dispatch")
    return result


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        data = join(csv.DictReader(f), Path(sys.argv[2]).read_text())
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow("model matrix k rows columns requested_fp32 path pipeline nmse".split())
    writer.writerows(data)
