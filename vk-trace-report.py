"""Join short projection results with a single diagnostic pipeline per request."""
import csv
from pathlib import Path
import sys


def join(rows, log):
    known = {}
    for filename in ("arithmetic.csv","quant-arithmetic.csv"):
        with open(Path(__file__).parent/"results"/"precision"/filename) as f:
            for row in csv.DictReader(f):
                shader = row["shader"]
                if row.get("format","Q8_0")!="Q8_0":
                    continue
                if shader.startswith("mul_mat_vec_") and not shader.startswith("mul_mat_vec_q8_0_"):
                    continue
                kind = "vector" if shader.startswith("mul_mat_vec_") else "matrix"
                known[kind,shader] = row.get("accumulator",row.get("declared"))
    seen = {}
    for line in log.splitlines():
        if not line.startswith("X2_PIPE "):
            continue
        _, kind, k, m, n, fp32, shader, pipeline = line.split(maxsplit=7)
        key = (k,m,n,fp32)
        if key in seen or kind not in ("matrix","vector") or not pipeline.strip():
            raise ValueError("ambiguous dispatch")
        if (kind,shader) not in known:
            raise ValueError("unaudited shader")
        acc = known[kind,shader]
        if fp32=="1" and acc!="float":
            raise ValueError("requested FP32 but selected half accumulator")
        seen[key] = (kind,shader,acc,pipeline)
    result = []
    for row in rows:
        if row["format"] != "q8_0":
            raise ValueError("expected Q8_0")
        shape = tuple(row[x] for x in ("k","rows","columns"))
        for flag in ("0","1"):
            if shape+(flag,) not in seen:
                raise ValueError("missing pipeline")
            kind,shader,acc,pipeline = seen.pop(shape+(flag,))
            result.append([row["model"],row["matrix"],*shape,flag,kind,shader,acc,pipeline,
                           row["fp32_nmse" if flag=="1" else "default_nmse"]])
    if seen or not result:
        raise ValueError("unpaired dispatch")
    return result


if __name__ == "__main__":
    with open(sys.argv[1]) as f:
        data = join(csv.DictReader(f), Path(sys.argv[2]).read_text())
    writer = csv.writer(sys.stdout,lineterminator="\n")
    writer.writerow("model matrix k rows columns requested_fp32 path shader declared_acc pipeline nmse".split())
    writer.writerows(data)
