"""Regression checks for the published X2 handoff and transfer measurements."""
import csv
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "results" / "offload"


def read(filename):
    with (ROOT / filename).open() as source:
        return list(csv.DictReader(source))


class OffloadStudy(unittest.TestCase):
    def test_long_placement(self):
        cases = read("q4cpu-15-extra-mm.csv")
        self.assertEqual(len(cases), 153)
        for n in (2048, 4096, 8192):
            rows = [r for r in cases if int(r["tokens"]) == n and r["source"] == "device"]
            self.assertEqual(len(rows), 27)
            for r in rows:
                self.assertEqual(r["top_match"], "1")
                self.assertLess(float(r["nmse"]), .001)
                if int(r["step"]):
                    self.assertEqual(float(r["nmse"]), 0)

    def test_kernel(self):
        direct, paired = read("direct.csv"), read("paired.csv")
        self.assertEqual(sum(int(r["outputs"]) for r in direct), 26130)
        self.assertEqual(len(paired), 16)
        self.assertTrue(all(int(r["changed"]) == 0 for r in direct + paired))

    def test_gate(self):
        runs = read("runs.csv")
        for task in ("document", "code", "reason"):
            by_mode = {r["run"]: r for r in runs if r["task"] == task}
            before = by_mode["q4fast-4-mm-count-control"]
            after = by_mode["q4gate-4-mm-count-gate"]
            self.assertEqual(int(after["passed"]), 9)
            self.assertEqual(before["cpu_sha256"], after["hybrid_sha256"])
            for key in ("read_bytes", "write_bytes", "waits", "splits"):
                self.assertLess(int(after[key]), int(before[key]))
        for r in runs:
            self.assertEqual(r["identical"] == "1", r["cpu_sha256"] == r["hybrid_sha256"])
            self.assertLessEqual(int(r["common_prefix"]), min(int(r["cpu_length"]), int(r["hybrid_length"])))
