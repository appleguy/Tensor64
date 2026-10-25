#!/usr/bin/env python3
"""The C oracle (sigref.h via host_test.c), the independent Python reference (sigref.py) and the ucode lane mapping agree."""
import os
from pathlib import Path
import re
import subprocess
import unittest

import lanesum_transform as lt
import sigref

HERE = Path(__file__).resolve().parent


class SigRefTests(unittest.TestCase):
    def test_c_oracle_equals_python_reference(self):
        exe = HERE / "obj" / "host_test"
        if not exe.is_file():
            self.skipTest("run `make host-test` first")
        out = subprocess.run([str(exe)], capture_output=True, text=True, check=True).stdout
        got = dict(re.findall(r"HOST_SIG fixture=(\d) sig=([0-9a-f]{96})", out))
        self.assertEqual(sorted(got), ["0", "1", "2", "3"])
        for f in range(4):
            self.assertEqual(got[str(f)], sigref.signature_hex(f), f)

    def test_mapping_matches_ucode_placement(self):
        # slot -> accumulator in the transform equals the vaddc operands actually emitted into the macro
        text = lt.kernel_text()
        macro = lt.variant_macro(text)
        ops = [ln.split() for ln in macro.splitlines() if ln.split()[0] == "vaddc"]
        got = [(int(o[1][2:4]), int(o[3][2:4])) for o in (x[:4] for x in ops)]
        self.assertEqual(got, [(25, 3), (26, 7), (27, 11), (26, 15)])
        for n in range(64):
            slot_src = {0: 3, 1: 7, 2: 11, 3: 15}[n % 4]
            acc = dict((s, a) for a, s in got)[slot_src]
            self.assertEqual(acc, lt.accumulator_of_vector(n))

    def test_wrap_fixture_exercises_carry(self):
        a, b, c = sigref.lane_sums(sigref.weight_image(3))
        self.assertEqual(a, [0xFFF0] * 8)       # 16 vectors of 0xFFFF
        self.assertEqual(b, [0xFFE0] * 8)       # 32 vectors of 0xFFFF
        self.assertEqual(c, [0xFFF0] * 8)

    def test_fixtures_differ(self):
        self.assertEqual(len({sigref.signature_hex(f) for f in range(4)}), 4)

    def test_mutation_changes_signature(self):
        tile = bytearray(sigref.weight_image(0))
        base = sigref.lane_sums(bytes(tile))
        tile[16 * 5 + 6] ^= 1
        self.assertNotEqual(sigref.lane_sums(bytes(tile)), base)


if __name__ == "__main__":
    unittest.main()
