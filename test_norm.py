"""Regression checks on the published X2 normalization and activation-packing runs."""
import csv
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results" / "norm"


def read(name):
    with (ROOT / name).open() as stream:
        return list(csv.DictReader(stream))


class NormalizationStudy(unittest.TestCase):
    def test_direct(self):
        for path, count, size, changed in [
            ("direct.csv", 33554432, "elements", "changed_elements"),
            ("pack-direct.csv", 26130, "outputs", "changed"),
        ]:
            rows = read(path)
            self.assertEqual(sum(int(r[size]) for r in rows), count)
            self.assertTrue(all(int(r[changed]) == 0 for r in rows))

    def test_identical_input_replay(self):
        rows = read("replay.csv")
        self.assertEqual(rows, read("pack-replay.csv"))
        self.assertEqual(len(rows), 279)
        for op, count in [("RMS_NORM", 29), ("SWIGLU", 14)]:
            matches = [r for r in rows if r["op"] == op and r["buffer"] == "OpenCL"]
            self.assertEqual(len(matches), count)
            self.assertTrue(all(int(r["changed"]) == 0 for r in matches))
        self.assertEqual([r["name"] for r in rows if int(r["changed"])],
                         ["ffn_gate-15", "ffn_up-15", "ffn_out-15", "result_output"])

    def test_responses(self):
        runs = read("runs.csv")
        self.assertEqual(len(runs), 37)
        refs = {}
        for run in runs:
            key = (run["task"], run["tokens"], run["prefill_threads"], run["decode_threads"])
            self.assertEqual(refs.setdefault(key, run["cpu_sha256"]), run["cpu_sha256"])
            self.assertEqual(run["identical"] == "1", run["cpu_sha256"] == run["hybrid_sha256"])
            self.assertEqual(int(run["passed"]), 9)
            self.assertEqual(int(run["common_prefix"]), int(run["cpu_length"]))
            self.assertEqual(run["identical"], "1")
        gate = [r for r in runs if r["run"].startswith("q4gate-15-")]
        self.assertEqual(len(gate), 12)
        self.assertEqual({int(r["tokens"]) for r in gate}, {2048, 4096, 8192})

    def test_normalization_control(self):
        for suffix in ("", "-extra"):
            self.assertEqual(read(f"q4gate-15{suffix}-mm-count-gate.csv"),
                             read(f"q4pack-15{suffix}-mm-count-gate-norm.csv"))

    def test_handoffs(self):
        for name in {r["run"] for r in read("runs.csv")}:
            data = read(name + ".csv")
            expected = 9 if "extra" in name else 1 if name == "api" else 3
            self.assertEqual(len(data), 17 * expected)
            for r in data:
                self.assertEqual(r["top_match"], "1")
                self.assertLess(float(r["nmse"]), .001)
                if r["source"] == "cpu":
                    self.assertEqual(float(r["nmse"]), 0)

    def test_synchronization(self):
        data = read("runs.csv")
        for task in ("document", "code", "reason"):
            by_run = {r["run"]: r for r in data if r["task"] == task}
            before = by_run["q4gate-15-mm-count-gate"]
            after = by_run["q4pack-15-mm-count-gate-norm"]
            for key in ("splits", "waits", "read_bytes", "write_bytes"):
                self.assertLess(int(after[key]), int(before[key]))
            self.assertEqual(int(after["finishes"]), 0)

    def test_benchmark(self):
        samples = read("pp2048.csv")
        self.assertEqual(len(samples), 30)
        for threads in ("12", "18"):
            for mode in ("cpu", "q4pack"):
                subset = [r for r in samples if r["threads"] == threads and
                          r["mode"] == mode and r["layers"] in ("0", "2")]
                self.assertEqual(len(subset), 6)
                self.assertTrue(all(float(r["tokens_per_s"]) > 0 for r in subset))
