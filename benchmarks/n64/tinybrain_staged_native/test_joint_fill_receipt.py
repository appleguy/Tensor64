"""Check both replacement schedules against the same synthetic carry histories."""
import unittest

from joint_fill_receipt import validate
from test_joint_carry_receipt import sample as carry


def sample(tokens=(31928, 21661, 25, 7), *, active=True):
    tag = "TBJF" if active else "TBJE"
    rows = carry(tokens).replace("TBJC,", tag+",").replace("tbjc29", tag.lower()+"29").splitlines()
    for i in range(1, len(tokens)+1):
        groups = 6 if i == 3 else 0
        n = 156 if active and groups else 0
        rows.insert(-3, f"{tag},FILL,i={i},groups={groups},submit={n},ready={n},claim={n}")
    return "\n".join(rows)


class TestFill(unittest.TestCase):
    def test_same_traffic(self):
        for tokens in ((1,), (6, 7), (9, 2, 1), (31928, 21661, 25, 7), (3, 6, 8, 12)):
            serial, early = [validate(sample(tokens, active=a).splitlines(), active=a)
                             for a in (False, True)]
            self.assertEqual(serial["waves"], early["waves"])
            for i, (a, b) in enumerate(zip(serial["phases"], early["phases"], strict=True)):
                if i:
                    x, y = a.pop("fill"), b.pop("fill")
                    self.assertEqual(x["groups"], y["groups"])
                    self.assertEqual((x["claim"], y["claim"]), (0, 156 if i == 3 else 0))
                self.assertEqual(a, b)

    def test_reject_wrong_arm_counts_and_order(self):
        for active in (False, True):
            raw = sample(active=active)
            row = next(r for r in raw.splitlines() if ",FILL,i=3," in r)
            for part in row.split(",")[2:]:
                name, value = part.split("=")
                altered = row.replace(part, f"{name}={int(value)+1}")
                with self.subTest(active=active, name=name), self.assertRaises(ValueError):
                    validate(raw.replace(row, altered), active=active)
            for bad in (sample(active=not active), carry(), raw.splitlines()[-1],
                        raw.replace(row, ""), raw.replace(row, row+"\n"+row),
                        raw.replace("i=1,groups=0", "i=1,groups=32"),
                        raw.replace("next=01ko", "next=01lo", 1),
                        raw.replace("sd=1176", "sd=1344"), raw.replace("overlap=307", "overlap=306")):
                with self.assertRaises(ValueError):
                    validate(bad, active=active)
            with self.assertRaises(ValueError):
                validate(raw, active=active, physical=False)


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
