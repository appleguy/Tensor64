"""Focused host checks for the automatic resident-head planner candidate."""
from copy import deepcopy
import json
import os
from pathlib import Path
import tempfile
import unittest

import joint_precision_v8 as precision
import planner_unpriced as producer


CAPACITY = precision.CAPACITY
LANDINGS = [(0x80000000, 0x80010000), (0x80010000, 0x80020000)]
CART = 0x10800800


def fixture(fences=()):
    rows = [104, 104, 104, 104, 72]
    head = []
    for i, count in enumerate(rows):
        item = dict(row=i*104, rows=count, lba=16137953+i,
                    valid_bytes=256, padded_bytes=512)
        if i in fences:
            item["fence"] = True
        head.append(item)
    doc = dict(sector_bytes=512, image="resident-head-test", image_lba=16136448, head=head)
    packets, paired = [], []
    address = CART
    for item in head:
        packet = dict(role="head", row=item["row"], lba=item["lba"], sectors=1,
                      valid_bytes=item["valid_bytes"], pi_bytes=item["padded_bytes"],
                      cart=address, ram=LANDINGS[0][0], offset=0, skip=0)
        packets.append(packet)
        wave_packet = dict(lba=item["lba"], source=address, bytes=item["padded_bytes"],
                           valid=item["valid_bytes"], row=item["row"], rows=item["rows"])
        if "fence" in item:
            wave_packet["fence"] = True
        paired.append(wave_packet)
        address += item["padded_bytes"]
    groups = [dict(role="head", requests=packets, actions=["serial"])]
    waves = [dict(role="head", packets=paired, actions=["serial"])]
    return doc, groups, waves, dict(head_cart=[CART, address])


class ResidentHead(unittest.TestCase):
    def test_b42_seed_action_parity(self):
        calibration = os.environ.get("T64_RESIDENT_HEAD_CALIBRATION")
        scratch = os.environ.get("T64_RESIDENT_HEAD_SCRATCH")
        if not calibration or not scratch:
            self.skipTest("set T64_RESIDENT_HEAD_CALIBRATION and T64_RESIDENT_HEAD_SCRATCH")
        expected = next(w for w in json.loads(Path(calibration).read_text())["waves"]
                        if w["role"] == "head")
        with tempfile.TemporaryDirectory(dir=scratch) as folder:
            root = Path(folder)
            workload = producer.DEPLOYMENT/"b42-workload.json"
            seed = producer.produce(workload, root/"seed")
            solve = producer.produce(workload, root/"solve", link=producer.DEPLOYMENT/"kernel-seed.nm")
            seed_waves = json.loads((seed.parent/"token-waves.json").read_text())["waves"]
            solve_waves = json.loads((solve.parent/"token-waves.json").read_text())["waves"]
            self.assertEqual([w for w in seed_waves if w["role"] != "head"],
                             [w for w in solve_waves if w["role"] != "head"])
            actual = next(w for w in solve_waves if w["role"] == "head")
            self.assertEqual(actual["actions"], expected["actions"])

    def test_interior_fence_preserves_early_neighbors_and_c_metadata(self):
        doc, groups, waves, memory = fixture(fences={2})
        self.assertTrue(producer._warm_head(groups, waves, doc, LANDINGS, memory))
        group, wave = groups[0], waves[0]
        rows = group["actions"]
        self.assertIs(rows, wave["actions"])
        at = {(request, op): i for i, (request, op, _, _) in enumerate(rows)}
        self.assertLess(at[1, "PI_ISSUE"], at[0, "USE"])
        self.assertGreater(at[2, "PI_ISSUE"], at[1, "USE"])
        self.assertLess(at[3, "PI_ISSUE"], at[2, "USE"])
        self.assertEqual([row[0] for row in rows if row[1] == "USE"], list(range(5)))
        self.assertEqual(rows[-1][:2], [4, "RELEASE"])
        source = (producer.HERE/"joint_actions.inc").read_text()
        emitted = precision.action_source(source, rows)
        self.assertEqual(precision.actions_from(emitted, "jg_head_two"), [tuple(row) for row in rows])
        for i, packet in enumerate(group["requests"]):
            slot = next(row[3] for row in rows if row[0] == i and row[1] == "USE")
            self.assertEqual(packet["cart"], CART+i*512)
            self.assertEqual(packet["ram"], LANDINGS[slot][0])
            self.assertIn(slot, (0, 1))

    def test_ineligible_grants_leave_serial_untouched(self):
        for layout in (LANDINGS[:1],
                       [(LANDINGS[0][0], LANDINGS[0][1]),
                        (LANDINGS[0][1]-64, LANDINGS[0][1]-64+CAPACITY)],
                       [LANDINGS[0], (LANDINGS[1][0], LANDINGS[1][1]-512)]):
            doc, groups, waves, memory = fixture()
            before = deepcopy((groups, waves))
            reasons = []
            self.assertFalse(producer._warm_head(groups, waves, doc, layout, memory, fallback=reasons))
            self.assertEqual((groups, waves), before)
            self.assertTrue(reasons)
        doc, groups, waves, memory = fixture()
        groups[0]["requests"][1]["cart"] += 512
        waves[0]["packets"][1]["source"] += 512
        before = deepcopy((groups, waves))
        self.assertFalse(producer._warm_head(groups, waves, doc, LANDINGS, memory))
        self.assertEqual((groups, waves), before)

    def test_no_eligible_edge_is_explicit_serial_fallback(self):
        doc, groups, waves, memory = fixture(fences={1, 2, 3, 4})
        before = deepcopy((groups, waves))
        reasons = []
        self.assertFalse(producer._warm_head(groups, waves, doc, LANDINGS, memory, fallback=reasons))
        self.assertEqual((groups, waves), before)
        self.assertIn("no eligible", reasons[0])


# Author · tensor64-console · session ID unavailable
