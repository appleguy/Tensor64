"""Synthetic b18 ATPI arms over the fixed placement control."""
import unittest

from joint_attention_receipt import validate
from test_joint_placement_receipt import sample as placed


def sample(tokens=(31928, 21661, 25, 7), *, active):
    tag = "TBJA" if active else "TBJQ"
    raw = placed(tokens).replace("TBJP,", tag+",").replace("tbjp29", tag.lower()+"29")
    rows = raw.splitlines()
    for i in range(1, len(tokens)+1):
        warm = int(i > 1)
        rows.insert(-3, f"{tag},ATPI,i={i},matrices={48*warm},pi={384*warm},"
                    f"overlap={336*warm if active else 0},join={384*warm},use={384*warm},"
                    f"release={384*warm},slot0={192*warm},slot1={192*warm},"
                    f"bytes={12140544*warm},wait={warm},span={warm}")
    return "\n".join(rows)


class TestJointAttention(unittest.TestCase):
    def test_matched_stop_and_cap(self):
        for tokens in ((1,), (6, 7), (9, 2, 1), (31928, 21661, 25, 7), (3, 6, 8, 12)):
            a, b = [validate(sample(tokens, active=x), active=x) for x in (True, False)]
            self.assertEqual(a["waves"], b["waves"])
            self.assertEqual(a["placement"], b["placement"])
            for i, (early, serial) in enumerate(zip(a["phases"], b["phases"])):
                if i:
                    self.assertEqual(early["atpi"].pop("overlap"), 336 if i>1 else 0)
                    self.assertEqual(serial["atpi"].pop("overlap"), 0)
                self.assertEqual(early, serial)

    def test_bad_arms_and_windows(self):
        for active in (True, False):
            raw = sample(active=active)
            other = sample(active=not active)
            spoof = other.replace(other[:4], raw[:4]).replace(other[:4].lower(), raw[:4].lower())
            row = next(s for s in raw.splitlines() if ",ATPI,i=2," in s)
            for part in row.split(",")[2:]:
                key, value = part.split("=")
                changed = row.replace(","+part, f",{key}={int(value)+1}")
                with self.subTest(key=key), self.assertRaises(ValueError):
                    validate(raw.replace(row, changed), active=active)
            for bad in (other, spoof, raw.replace(row+"\n", ""), raw.replace(row, row+"\n"+row),
                        raw.replace(row, row.replace(raw[:4], other[:4])),
                        raw.replace("wait=0,span=0", "wait=0,span=1"),
                        raw.replace("wait=1", "wait=0"), raw.replace("slot0=192", "slot0=384"),
                        raw.replace("overlap=307", "overlap=306"), raw.splitlines()[-1]):
                with self.assertRaises(ValueError):
                    validate(bad, active=active)
            with self.assertRaises(ValueError):
                validate(raw, physical=False, active=active)


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
