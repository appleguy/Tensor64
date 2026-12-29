"""Synthetic TBJC histories with a protected hit, paid refill and subsequent hit."""
import json
from pathlib import Path
import unittest

from joint_carry_receipt import PLACE_PIN, validate
from joint_placement_receipt import placement_pin, plan_rows
from test_joint_receipt import sample as fixed
from test_joint_placement_receipt import diagnostic


def layout():
    return plan_rows(json.loads(Path(__file__).with_name("placement.json").read_text()))


def sample(tokens=(31928, 21661, 25, 7)):
    rows = fixed(tokens).splitlines()
    pos = next(i for i, row in enumerate(rows) if ",WAVE," in row)
    rows[pos:pos] = layout()
    for i, row in enumerate(rows):
        if ",EXP,i=3," in row:
            # Six HALF fills, eighteen HALF bypasses, twenty-four Q4 bypasses.
            # SD still pays for all 48. Only the 42 bypasses use JOINT.
            rows[i] = ("TBJG,EXP,i=3,fills=168,hits=0,bypass=1176,fill_bytes=4706304,"
                       "hit_bytes=0,bypass_bytes=30584832")
        elif ",JOINT,i=3," in row:
            rows[i] = ("TBJG,JOINT,i=3,sd=1176,early=1092,ready=1176,pi=1484,"
                       "overlap=307,join=1484,use=1484,release=1484,slot0=1330,slot1=154")
        elif ",WAVE," in row and int(row.split(",l=")[1].split(",")[0]) in (0, 3, 6, 9, 10, 11):
            if ",i=3," in row:
                rows[i] = row.replace("next=012o", "next=01ko")
            elif ",i=4," in row:
                # Expert 20 is now a hit. Keep 0, 1 and 20 while requesting 2.
                rows[i] = row.split("prior=")[0] + "prior=01ko,next=01ko,fan=111000000000000000001000"
    return "\n".join(rows).replace("TBJG,", "TBJC,").replace("TBJP,", "TBJC,").replace("tbjg28", "tbjc29")


class TestCarry(unittest.TestCase):
    def test_paid_then_reused(self):
        self.assertEqual(placement_pin(layout()), PLACE_PIN)
        for tokens in ((1,), (6, 7), (9, 2, 1), (31928, 21661, 25, 7), (3, 6, 8, 12)):
            raw = sample(tokens)
            result = validate(raw.splitlines())
            self.assertEqual(result["terminal"], raw.splitlines()[-1])
            self.assertEqual(result["media"]["build"], "tbjc29")
            phases = result["phases"]
            self.assertEqual(sum(p["sd_calls"] for p in phases), result["state"]["stages"])
            self.assertEqual([p["joint"]["early"] for p in phases[1:]],
                             [3068, 728, 1092, 416][:len(tokens)])
            if len(tokens) >= 3:
                self.assertEqual(result["waves"][24]["fill"], 1 << 20)
                self.assertEqual(phases[3]["pi_bytes"] - phases[3]["sd_bytes"], 32305664)
            if len(tokens) == 4:
                self.assertEqual(result["waves"][36]["hit"], (1 << 20) | 3)

    def test_reject_changed_owner_demand_and_accounting(self):
        raw = sample()
        wrong_layout = raw.replace("\n".join(layout()).replace("TBJP,", "TBJC,"),
                                   "\n".join(plan_rows(diagnostic())).replace("TBJP,", "TBJC,"))
        with self.assertRaisesRegex(ValueError, "registered placement"):
            validate(wrong_layout)
        for old, new in (("tbjc29", "tbjh29"), ("TBJC,WAVE", "TBJH,WAVE"),
                         ("ok=1", "ok=0"), ("next=01ko", "next=01lo"),
                         ("next=01ko", "next=0k2o"), ("next=01ko", "next=012o"),
                         ("prior=01ko", "prior=012o"), ("next=012o,fan=01111", "next=013o,fan=01111"),
                         ("i=3,l=1,q=3,prior=012o,next=012o", "i=3,l=1,q=3,prior=012o,next=01ko"),
                         ("fills=168,hits=0", "fills=0,hits=168"), ("fill_bytes=4706304", "fill_bytes=0"),
                         ("sd=1176,early=1092", "sd=1344,early=1248"), ("slot0=1330", "slot0=1331")):
            with self.subTest(old=old, new=new):
                self.assertIn(old, raw)
                with self.assertRaises(ValueError):
                    validate(raw.replace(old, new, 1))
        for bad in (fixed(), raw.splitlines()[-1], "TBJC,NO_CART", "TBJC,FAIL"):
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaises(ValueError):
            validate(raw, physical=False)


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
