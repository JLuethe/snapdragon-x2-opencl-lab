import subprocess
import tempfile
import unittest
from pathlib import Path

from layout_results import node, order_stats


class TestLayout(unittest.TestCase):
    def test_placement(self):
        cpu = "node #20 (MUL_MAT_ID): up-51 (43K) [ CPU ] input [OpenC ]"
        with self.assertRaises(ValueError):
            node(cpu, "MUL_MAT_ID")
        gpu = "node #20 (MUL_MAT_ID): up-51 (43K) [OpenC ]"
        self.assertEqual(node(cpu + "\n" + gpu, "MUL_MAT_ID"), gpu)
        with self.assertRaises(ValueError):
            node(gpu, "MUL_MAT_ID", "up-50 ")
        with self.assertRaises(ValueError):
            node(gpu, "MUL_MAT")

    def test_reorder(self):
        log = "...ordered,blk.0,256,1.25\n.ordered,blk.1,64,0.125\n"
        self.assertEqual(order_stats(log), (2, 320, 1.375))
        with self.assertRaises(ValueError):
            order_stats(log + log)

    def test_fence_state(self):
        code = r"""
#include <cassert>
#include <cstdint>
using cl_command_queue = int*;
using cl_bool = int;
using cl_int = int;
constexpr int CL_SUCCESS = 0;
#include "queue-idle.h"
int main() {
    int a, b;
    using namespace lab_idle;
    auto idle = [](int *q) { bool skip; before(q, &skip); return skip; };
    assert(!idle(&a));
    transfer(&a, true, [] { return 0; });
    assert(idle(&a) && !idle(&b));
    auto epoch = before(&a);
    submit([] { return 0; });
    after(&a, epoch);
    assert(!idle(&a));
    after(&a, before(&a));
    assert(idle(&a));
    transfer(&a, false, [] { return 0; });
    assert(!idle(&a));
    transfer(&a, true, [] { return -1; });
    assert(!idle(&a));
    transfer(&a, true, [] { submit([] { return 0; }); return 0; });
    assert(!idle(&a));
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "queue"
            subprocess.run(["c++", "-std=c++17", "-I.", "-x", "c++", "-", "-o", binary],
                           input=code, text=True, check=True)
            subprocess.run([binary], check=True)
