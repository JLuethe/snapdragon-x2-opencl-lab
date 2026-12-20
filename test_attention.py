import itertools
import unittest
from pathlib import Path

from attention_results import read, slices, summarize


class AttentionTests(unittest.TestCase):
    def test_dispatch_count(self):
        self.assertEqual([slices(k) for k in (2048, 4096, 6144, 8192)], [16, 32, 49, 64])
        for keys in (4096, 6144, 8192):
            step = 262144 // keys
            covered = [q for i in range(0, 2048, step) for q in range(i, min(2048, i + step))]
            self.assertEqual(covered, list(range(2048)))

    def test_four_packed_bytes(self):
        for values in itertools.product(range(16), repeat=4):
            packed = int.from_bytes(values, "little")
            signed = (packed + 0x78787878) ^ 0x80808080
            self.assertEqual(signed.to_bytes(4, "little"), bytes((v - 8) & 255 for v in values))

    def test_replay_requires_gpu(self):
        data = read(Path("results/layout/gpu-replay.csv"))
        self.assertEqual(summarize(data)[:3], [48, 9946611, 15759898])
        with self.assertRaises(ValueError):
            summarize(data[:-1])
        next(r for r in data if r["op"] == "ROPE")["buffer"] = "CPU"
        with self.assertRaises(ValueError):
            summarize(data)

    def test_attention_replay(self):
        for name in ("precise", "stream"):
            rows = read(Path("results/attention") / (name + ".csv"))
            self.assertEqual(summarize(rows), [0, 0, 0, 0])

    def test_end_to_end(self):
        rows = read(Path("results/attention/runs.csv"))
        long, = [r for r in rows if r["run"] == "long"]
        self.assertEqual((long["passed"], long["identical"], long["common_prefix"]), ("9", "1", "128"))
        self.assertEqual((long["tokens"], long["finishes"]), ("8192", "2640"))
        for mode in ("q4attn", "q4share", "q4stream"):
            batch = [r for r in rows if r["run"] == mode + "-17-count-gpu"]
            self.assertEqual([r["task"] for r in batch], ["document", "code", "reason"])
            for r in batch:
                self.assertEqual((r["passed"], r["identical"]), ("9", "1"))
                self.assertEqual(r["cpu_sha256"], r["hybrid_sha256"])
