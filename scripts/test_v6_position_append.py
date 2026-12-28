"""Offline tests for the V6PA schedule and Count intervals."""
from itertools import product
import unittest

from scripts.test_v6_paired_runs import packet
import v6_position_append_log as pa


def receipt():
    lines, emit = packet("V6PA")
    emit("BOOT", build="v6pa28", schema=1, ctx=128, heads=12, kv=4, dim=64,
         count_hz=46875000, cases=80)
    emit("PLAN", pos="0/31/63/64/127", lastq="1/0", arms="rhfssfhr", layers=12)
    base = 2**32-7
    for i, (pos, lastq, arm) in enumerate(product((0,31,63,64,127), (1,0), "rhfssfhr")):
        for layer in range(12):
            build = int(arm == "r" or layer == 0)
            phase = (base + 4 + 8*build) % 2**32
            end = (phase + 16) % 2**32
            emit("TIME", id=i, layer=layer, q=int(layer != 11 or lastq), build=build,
                 start=base, phase=phase, end=end)
            base = (end+53) % 2**32
        emit("CHECK", id=i, pos=pos, lastq=lastq, arm=arm, q_bad=0, kv_bad=0,
             guard_bad=0, phase_bad=0, ok=1)
    emit("END", cases=80, errors=0)
    return lines


class PositionAppend(unittest.TestCase):
    def test_order_wrap_and_untimed_gaps(self):
        result = pa.verify(receipt())
        self.assertFalse(result["timing_usable"])
        self.assertEqual(len(result["cases"]), 80)
        for row in result["cases"]:
            self.assertEqual(row["phase_count"], 144 if row["arm"] == "r" else 56)
            self.assertEqual(row["wall"], row["phase_count"]+192)
            self.assertEqual(sum(t["q"] for t in row["layers"]), 11 + row["lastq"])

    def test_reject(self):
        raw = "\n".join(receipt())
        for old,new in (("v6pa28","x"), ("63/64","63/65"), ("phase=5","phase=21"),
                        ("start=4294967289","start=4294967296"), ("layer=0","layer=1"),
                        ("build=0","build=1"), ("q=0,","q=1,"), ("arm=s","arm=f"),
                        ("id=0","id=1"), ("guard_bad=0","guard_bad=1"),
                        ("phase_bad=0","phase_bad=1"), ("kv_bad=0","kv_bad=1"),
                        ("q_bad=0","q_bad=1"), ("ok=1","ok=0"), ("errors=0","errors=1")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                pa.verify(raw.replace(old,new,1).splitlines())
        with self.assertRaises(ValueError):
            pa.verify(receipt()[:-2])


# Author · tensor64-console · Codex GPT-6 · 01a2b5aa-c486-73a3-aae1-6e24273431b2 · trial-dlq.12.45.24.119
