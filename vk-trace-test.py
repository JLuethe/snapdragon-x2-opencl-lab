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
            shader = "mul_mat_vec_q8_0_f32_f32" if route=="vector" else (
                "matmul_quant_f32_dot2" if flag=="1" else "matmul_quant_f32_dot2_f16acc")
            markers.append(f"X2_PIPE {route} {r['k']} {r['rows']} {r['columns']} {flag} {shader} mock {flag}")
    data = join(rows,"\n".join(reversed(markers)))
    assert len(data)==12 and all(x[-2]=="mock "+x[5] for x in data)
    for bad in (markers[:-1], markers+markers[:1],
                markers+["X2_PIPE matrix 1 1 1 0 matmul_f16 extra"],
                [x.replace("mul_mat_vec_q8_0_f32_f32","unknown") for x in markers],
                [x.replace("matmul_quant_f32_dot2 mock","matmul_quant_f32_dot2_f16acc mock") for x in markers],
                [x.replace("X2_PIPE vector","X2_PIPE matrix") for x in markers]):
        try:
            join(rows,"\n".join(bad))
        except ValueError:
            continue
        raise AssertionError("accepted inconsistent markers")
print("24 synthetic dispatches paired, twelve malformed logs rejected")
