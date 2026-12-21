"""Test shape pairing against both saved numerical reports and synthetic dispatches."""
import csv
from runpy import run_path

join = run_path("vk-trace-report.py")["join"]
for model in ("qwen","cascade-v2a"):
    with open("results/precision/"+model+".csv") as f:
        rows = list(csv.DictReader(f))
    markers = []
    for r in rows:
        route = "vector" if r["columns"]=="1" else "matrix"
        for flag in "01":
            markers.append(f"X2_PIPE {route} {r['k']} {r['rows']} {r['columns']} {flag} mock {flag}")
    data = join(rows,"\n".join(reversed(markers)))
    assert len(data)==12 and all(x[-2]=="mock "+x[5] for x in data)
    for bad in (markers[:-1], markers+markers[:1], markers+["X2_PIPE matrix 1 1 1 0 extra"]):
        try:
            join(rows,"\n".join(bad))
        except ValueError:
            continue
        raise AssertionError("accepted inconsistent markers")
print("24 synthetic dispatches paired, six malformed logs rejected")
