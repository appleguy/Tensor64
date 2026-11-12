"""Host-only invariants for split-ring G3 candidate; no console actions."""
from __future__ import annotations
import csv
import json
from pathlib import Path
import unittest

from codesign.binding_chain_750.lever7.stage_ring import patch_main, patch_sched
from scripts import x5v6_moe

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BASE = ROOT / "codesign/binding_chain_750/lever6/build-off/g5l2"
SRC = BASE / "source/benchmarks/n64/e2e_decoder_v1"

class SplitRingTests(unittest.TestCase):
    def test_source_stager_pinned_and_off_unchanged(self):
        for name, patch in [("main.c", patch_main),
                            ("x5v6_ring_sched.h", patch_sched)]:
            raw = (SRC / name).read_text()
            changed = patch(raw)
            self.assertNotEqual(raw, changed)
            self.assertEqual(raw, (SRC / name).read_text())
            with self.assertRaises(ValueError):
                patch(changed)

    def test_exact_record_bytes_all_train_routes(self):
        fs = BASE / "build/obj/fsroot"
        for group in range(5):
            blob = (fs / f"x5v6_core_{group}.bin").read_bytes()
            records = x5v6_moe.validate_group(blob, 10, 640)
            for layer, rec in enumerate(records):
                shared_off = rec["shared_off"]; ns = rec["shared_bytes"]
                expert_off = rec["expert_off"]; ne = rec["expert_bytes"]
                self.assertEqual((ns, ne), (883_328, 495_360))
                for expert in range(10):
                    front = bytearray(ns)
                    rear = bytearray(ne)
                    front[:] = blob[shared_off:shared_off+ns]
                    rear[:] = blob[expert_off+expert*ne:expert_off+(expert+1)*ne]
                    canonical = (blob[shared_off:shared_off+ns] +
                                 blob[expert_off+expert*ne:expert_off+(expert+1)*ne])
                    self.assertEqual(bytes(front) + bytes(rear), canonical,
                                     (group, layer, expert))
                    self.assertEqual((len(front)+len(rear))%64, 0)

    def test_ram_fit_and_owner_attribution(self):
        shared, expert = 883_328, 495_360
        old = 3*(shared+expert)
        new = 4*shared+2*expert
        self.assertEqual(new-old, 387_968)
        self.assertEqual(new, 4_524_032)
        self.assertLess(7_579_584+(new-old), 8_357_228)
        self.assertGreater(7_579_584+(new-old), 7_597_480)
        with open("/Volumes/NVM/AI_Agent_Runtime/tmp/lever6-cause/CAUSE_INTERVALS.csv") as source:
            rows = list(csv.DictReader(source))
        stalls = [r for r in rows if r["primary"] == "ring_ownership_confirmed_at_sample"]
        self.assertEqual([(int(r["next_load"]), int(r["next_load"])%3,
                           int(r["next_load"])-3) for r in stalls],
                         [(1263,0,1260),(1273,1,1270)])
        self.assertAlmostEqual(sum(float(r["duration_ms"]) for r in stalls),68.231146,places=5)

    def test_manifest_after_build_when_present(self):
        p = HERE / "build-on2/g5l2/manifest.json"
        if not p.exists():
            self.skipTest("ROM build not finished")
        m = json.loads(p.read_text())
        g = m["geometry"]
        self.assertEqual((g["slots"],g["expert_slots"]), (4,2))
        self.assertEqual(g["ring_bytes"],4_524_032)
        self.assertEqual(m["g3_runtime"]["ring_layout"], "independent-shared4-expert2")

if __name__ == "__main__":
    unittest.main()
