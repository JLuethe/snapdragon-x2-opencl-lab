"""Exercise recovery and route selection on a machine without accelerators."""

import contextlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from serve import CONTEXT, Engine


class WorkerStub:
    def __init__(self, kind, model, folder, stack, context, timeout, private):
        self.proc = Mock()
        self.proc.poll.return_value = None
        self.tokens = 0
        self.kind = kind
        self.folder = folder
        self.stopped = False
        stack.callback(self.stop)

    def stop(self):
        self.stopped = True

    def erase(self):
        self.tokens = 0

    def post(self, route, **args):
        if route == "tokenize":
            return {"tokens": list(range(len(args["content"])))}
        if route == "completion":
            total = len(args["prompt"])
            count = max(1, total - self.tokens)
            self.tokens = total
            return {"content": "OK", "tokens": [42], "timings": {"prompt_n": count, "predicted_n": 1}}
        path = self.folder / args["filename"]
        if route.endswith("=save"):
            path.write_text(str(self.tokens))
            return {"n_saved": self.tokens}
        if route.endswith("=restore"):
            self.tokens = int(path.read_text())
            return {"n_restored": self.tokens}
        raise ValueError(route)


class Routing(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(contextlib.ExitStack())
        self.folder = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(patch("serve.Worker", WorkerStub))
        self.engine = Engine("test", "htp", 512, self.folder, stack)

    def test_cpu_and_context(self):
        self.assertEqual(self.engine.cpu.kind, "htp-cpu")
        for _ in range(2):
            result = self.engine.complete("x" * 511, 16)
            self.assertEqual(result["route"], "cpu")
            self.assertEqual(result["cpu_prompt_tokens"], 511)
        with self.assertRaises(OverflowError):
            self.engine.complete("x" * CONTEXT, 1)
        self.assertIsNone(self.engine.gpu)

    def test_warm_policy(self):
        self.engine.threshold = None
        self.assertEqual(self.engine.complete("s" * 1024, 16)["route"], "cpu")
        self.assertEqual(self.engine.complete("m" * 2048, 16)["route"], "htp")
        self.assertEqual(self.engine.complete("s" * 1024, 16)["route"], "htp")

    def test_fp16_prompt_cap(self):
        stack = self.enterContext(contextlib.ExitStack())
        engine = Engine("test", "htp-fp16", None, self.folder, stack)
        self.assertEqual(engine.cpu.kind, "htp-cpu")
        for n in (512, 1535, 2049, 16384):
            self.assertEqual(engine.complete("x" * n, 8)["route"], "cpu")
        self.assertIsNone(engine.gpu)
        for n in (1536, 512, 2048):
            self.assertEqual(engine.complete("x" * n, 8)["route"], "htp-fp16")
        engine.threshold = 1
        self.assertEqual(engine.complete("x" * 2049, 8)["route"], "cpu")

    def test_threshold(self):
        for n in (512, 2048, 16384):
            result = self.engine.complete("x" * n, 16)
            self.assertEqual(result["route"], "htp")
            self.assertEqual(result["cpu_prompt_tokens"], 1)
            self.assertFalse((self.folder / "transfer.bin").exists())

    def test_checked_generation(self):
        engine = Engine("test", "htp-verified", 1, self.folder, self.enterContext(contextlib.ExitStack()))
        self.assertEqual(engine.complete("x" * 2048, 12)["route"], "htp-verified")
        self.assertEqual(engine.complete("x" * 2049, 12)["route"], "cpu")
        post = engine.cpu.post
        for tokens in ([43], []):
            def corrupt(route, **args):
                response = post(route, **args)
                if route == "completion" and args["cache_prompt"]:
                    response.update(tokens=tokens, content="bad")
                return response
            engine.cpu.post = corrupt
            result = engine.complete("x" * 512, 12)
            self.assertEqual(result["route"], "cpu-reference")
            self.assertEqual(result["content"], "OK")
            self.assertEqual(result["verification"], "mismatch" if tokens else "missing-tokens")
            self.assertFalse((self.folder / "transfer.bin").exists())

    def test_checked_worker_recovery(self):
        engine = Engine("test", "htp-verified", 1, self.folder, self.enterContext(contextlib.ExitStack()))
        with patch.object(engine, "restore", side_effect=TimeoutError):
            result = engine.complete("x"*1024, 8)
            self.assertEqual(result["route"], "fallback")
            self.assertEqual(result["cpu_prompt_tokens"], 1024)
        self.assertEqual(engine.complete("x"*1024, 8)["verification"], "match")

    def test_rollback(self):
        self.engine.complete("x" * 512, 16)
        old_host = self.engine.cpu
        old_gpu = self.engine.gpu
        post = old_host.post

        def truncate(route, **args):
            if route.endswith("=restore"):
                return {"n_restored": 1}
            return post(route, **args)

        old_host.post = truncate
        result = self.engine.complete("y" * 600, 16)
        self.assertEqual(result["route"], "fallback")
        self.assertEqual(result["cpu_prompt_tokens"], 600)
        self.assertTrue(old_host.stopped and old_gpu.stopped)
        self.assertFalse((self.folder / "transfer.bin").exists())
        self.assertEqual(self.engine.complete("z" * 600, 16)["route"], "htp")


if __name__ == "__main__":
    unittest.main()
