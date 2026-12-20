"""Check the complete sweep and summarize layer drift without retaining activations."""
import csv
import math
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "results/scaling")


def load(name):
    with (root / name).open() as stream:
        data = list(csv.DictReader(stream))
    for row in data:
        if not 0 <= float(row["nmse"]) < math.inf:
            raise ValueError(name)
    return data


def traces(mode):
    sets = [load(f"{mode}-{i:02}.csv") for i in range(3)]
    for rows in sets:
        if [int(r["index"]) for r in rows] != list(range(279)):
            raise ValueError("Unexpected graph")
    for group in zip(*sets):
        if len({(r["name"], r["op"], r["elements"]) for r in group}) != 1:
            raise ValueError("Mismatched graph")
    replay = sets[2]
    projections = [r for r in replay if r["op"] == "MUL_MAT"]
    if len(projections) != 113 or any(int(r["checked_inputs"]) <= 0 for r in projections):
        raise ValueError("Missing activation comparisons")
    q4 = [r for r in projections if r["weights"] == "q4_0" and int(r["checked_inputs"]) > 8192]
    exact = sum(int(r["changed"]) == 0 for r in q4)
    print(mode, "exact batched Q4_0", exact, "/", len(q4))
    if mode == "q4cpu" and exact != 107:
        raise ValueError("Q4_0 regression")
    for layer in range(16):
        # Last residual covers only the selected token. Do not compare its shape to earlier rows.
        matches = [next(r for r in rows if r["name"] == f"l_out-{layer}") for rows in sets[:2]]
        yield [mode, layer, matches[0]["elements"], *(r["nmse"] for r in matches)]


def summarize(path):
    data = load(path.name)
    extra = "-extra" in path.stem
    lengths = (2048, 4096, 8192) if extra else (2048,)
    tasks = ("api", "bench", "graph") if extra else ("document", "code", "reason")
    keys = [(int(r["tokens"]), r["task"], r["source"], int(r["step"])) for r in data]
    expected = [(n, task, src, step) for n in lengths for task in tasks
                for src in ("cpu", "device") for step in range(int(src == "cpu"), 9)]
    if keys != expected or any(r["top_match"] not in ("0", "1") for r in data):
        raise ValueError(path)
    if any(float(r["nmse"]) or r["top_match"] != "1" for r in data if r["source"] == "cpu"):
        raise ValueError("CPU control failed")
    if path.stem.startswith("q4cpu-4-"):
        for r in data:
            if (float(r["nmse"]) >= .001 or r["top_match"] != "1"
                    or (int(r["step"]) and float(r["nmse"]) != 0)):
                raise ValueError(f"Four-layer regression in {path}: {r}")
    for n in lengths:
        rows = [r for r in data if r["source"] == "device" and int(r["tokens"]) == n]
        errors = [float(r["nmse"]) for r in rows]
        matches = [r["top_match"] == "1" for r in rows]
        yield [path.stem, n, len(rows), sum(e < .001 for e in errors), sum(matches),
               sum(e < .001 and match for e, match in zip(errors, matches)), max(errors)]


def save(name, header, data):
    with (root / name).open("w") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header.split())
        writer.writerows(data)


direct = load("vector.csv")
if ([(r["type"], int(r["k"])) for r in direct] !=
        [(kind, k) for kind in ("q4_0", "q4_1") for k in (32, 2048, 8192)]
        or any(int(r["outputs"]) != 4355 or int(r["changed"]) or float(r["nmse"]) for r in direct)):
    raise ValueError("Standalone GEMM failed")
save("layers.csv", "mode layer elements ordinary_nmse reset_every_four_nmse",
     [row for mode in ("tile128", "q4cpu") for row in traces(mode)])
runs = ("tile128-3-extra", "tile128-4-extra", "q4cpu-4-mm", "q4cpu-4-extra-mm", "q4cpu-15-mm")
save("summary.csv", "run tokens total numerical top both peak_nmse",
     [row for run in runs for row in summarize(root / (run + ".csv"))])

# Compare all-token residuals only. Layer 15 has already selected the final token.
def chart():
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="960" height="450" viewBox="0 0 960 450">',
        '<title>Residual error after each transformer block on the 512-token document</title>',
        '<rect width="960" height="450" fill="#101f30" rx="12"/>',
        '<g font-family="sans-serif" fill="#f1f5fb" font-size="15">',
        '<text x="32" y="40" font-size="24" font-weight="bold">How error builds across layers</text>',
        '<text x="32" y="70">512 tokens · normalized mean squared error · logarithmic scale · lower is better</text>',
    ]
    with (root / "layers.csv").open() as stream:
        rows = list(csv.DictReader(stream))

    def y(value):
        return 115 + 80 * (-4 - math.log10(value))

    for power in range(4, 8):
        pos = y(10**-power)
        lines.append(f'<path d="M85 {pos}H925" stroke="#365069"/>')
        lines.append(f'<text x="32" y="{pos+5}">1e−{power}</text>')
    for i in range(15):
        x = 85 + 60*i
        lines.append(f'<text x="{x}" y="383" text-anchor="middle">{i}</text>')
        if i in (3, 7, 11):
            lines.append(f'<path d="M{x+30} 100V363" stroke="#8298af" stroke-dasharray="3 5"/>')
    for mode, key, color, title, left in [
        ("tile128", "ordinary_nmse", "#fbb565", "tile128", 40),
        ("q4cpu", "ordinary_nmse", "#62dac5", "CPU-style Q4", 232),
        ("q4cpu", "reset_every_four_nmse", "#baa7ff", "CPU-style Q4 with CPU residuals after 3, 7 and 11", 442),
    ]:
        points = [(85 + 60*int(r["layer"]), y(float(r[key]))) for r in rows
                  if r["mode"] == mode and int(r["layer"]) < 15]
        coords = " ".join(f"{x},{v:.1f}" for x, v in points)
        lines.append(f'<polyline points="{coords}" stroke="{color}" stroke-width="3" fill="none"/>')
        lines.extend(f'<circle cx="{x}" cy="{v:.1f}" r="4" fill="{color}"/>' for x, v in points)
        lines.append(f'<text x="{left}" y="424" fill="{color}">●  {title}</text>')
    lines.append("</g></svg>")
    (root / "layers.svg").write_text("\n".join(lines) + "\n")


chart()
