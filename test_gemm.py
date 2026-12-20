"""Check the published X2 matrix measurements without requiring an OpenCL runtime."""
import csv
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results" / "gemm"


def read(name):
    with (ROOT / name).open() as stream:
        return list(csv.DictReader(stream))


class GemmStudy(unittest.TestCase):
    def test_replay(self):
        previous = read("../norm/pack-replay.csv")
        new = read("tile-replay.csv")
        self.assertEqual([r["name"] for r in previous if int(r["changed"])],
                         ["ffn_gate-15", "ffn_up-15", "ffn_out-15", "result_output"])
        columns = ("index", "op", "name", "buffer", "elements", "weights", "checked_inputs")
        for old, row in zip(previous, new, strict=True):
            self.assertEqual([old[k] for k in columns], [row[k] for k in columns])
            self.assertEqual(float(row["max_abs"]), 0)
            self.assertEqual(int(row["changed"]), 0)
        self.assertEqual(len(new), 279)
        self.assertEqual(new, read("replay.csv"))
        self.assertEqual(new, read("vec-replay.csv"))

    def test_full_replay(self):
        data = read("exact-replay.csv")
        self.assertEqual(len(data), 279)
        self.assertTrue(all(int(r["changed"]) == 0 for r in data))
        gpu = [r for r in data if r["buffer"] == "OpenCL" and r["op"] == "MUL_MAT"]
        self.assertEqual(len(gpu), 113)
        self.assertEqual([r["name"] for r in gpu if r["weights"] == "q4_1"], ["ffn_out-0", "ffn_out-1"])

    def test_kernel(self):
        direct = read("direct.csv")
        self.assertEqual(direct, read("affine.csv"))
        self.assertEqual(sum(int(r["outputs"]) for r in direct), 26331)
        self.assertEqual(sum(r["n"] == "1" for r in direct), 3)
        paired = read("paired.csv")
        self.assertEqual([(r["bm"], r["bn"]) for r in paired],
                         [(str(n), str(n)) for n in (64, 32, 32, 64)*3])
        for r in direct + paired + read("sweep.csv") + read("wide.csv"):
            self.assertEqual(int(r["changed"]), 0)

    def test_allocations(self):
        data = read("allocations.csv")
        self.assertEqual(len(data), 23)
        events = read("events.csv")
        for row in data:
            key = (row["run"], row["task"])
            measured = [r for r in events if (r["run"], r["task"]) == key]
            self.assertEqual(sum(int(r["calls"]) for r in measured), int(row["submissions"]))
            self.assertTrue(all(int(r["nanoseconds"]) > 0 for r in measured))
            counts = tuple(int(row[k]) for k in ("buffers", "bytes", "kernels_created"))
            if row["run"] == "q4pack":
                self.assertEqual(counts, (18, 108*1024*1024, 18))
            elif row["task"] == "document":
                self.assertEqual(counts, (2, 23592960, 2 if "-17-" in row["run"] else 1))
            else:
                self.assertEqual(counts, (0, 0, 0))

    def test_handoffs(self):
        runs = read("runs.csv")
        self.assertEqual(len(runs), 42)
        for run in runs:
            if run["run"].startswith("q4vec-17-"):
                self.assertEqual(int(run["passed"]), {"document": 5, "code": 8, "reason": 6}[run["task"]])
                if run["task"] == "document":
                    self.assertEqual(run["common_prefix"], "7")
                    self.assertEqual(run["identical"], "0")
                continue
            self.assertEqual(run["passed"], "9")
            self.assertEqual(run["cpu_sha256"], run["hybrid_sha256"])
            self.assertEqual(run["common_prefix"], run["cpu_length"])
        for label in {r["run"] for r in runs}:
            rows = read(label + ".csv")
            self.assertEqual(len(rows), 153 if "-extra-" in label else 51)
            if label.startswith("q4vec-17-"):
                self.assertEqual(sum(r["top_match"] == "0" for r in rows), 1)
                continue
            for row in rows:
                self.assertEqual(row["top_match"], "1")
                if row["source"] == "cpu" or not label.startswith("q4reuse"):
                    self.assertEqual(float(row["nmse"]), 0)
                else:
                    self.assertLess(float(row["nmse"]), .001)

    def test_speed_controls(self):
        samples = read("pp2048.csv")
        self.assertEqual(len(samples), 36)
        self.assertEqual(sum(r["mode"] == "cpu" for r in samples), 9)
        self.assertEqual({r["layers"] for r in samples}, {"0", "3", "4", "15", "17"})
        self.assertTrue(all(float(r["tokens_per_s"]) > 0 for r in samples))
