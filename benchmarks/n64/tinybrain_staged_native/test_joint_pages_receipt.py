"""Test both page schedules over fixed-placement synthetic WAVE rows."""
import unittest

from joint_pages_receipt import validate
from test_joint_attention_receipt import sample as attention


def sample(tokens=(31928, 21661, 25, 7), *, active, attention_early=True):
    tag = "TBJY" if active else "TBJW"
    donor = "TBJA" if attention_early else "TBJQ"
    raw = attention(tokens, active=attention_early)
    rows = raw.replace(donor+",", tag+",").replace(donor.lower()+"29", tag.lower()+"29").splitlines()
    # From the synthetic demands, independent of the physical b18 routes.
    for i, count in enumerate((118, 28, 48, 16)[:len(tokens)], 1):
        before, after = (15*count, 0) if active else (0, 15*count)
        rows.insert(-3, f"{tag},PAGES,i={i},a={8*count},b={8*count},before={before},after={after}")
    return "\n".join(rows)


class TestJointPages(unittest.TestCase):
    def test_command_clock_namespaces_and_strict_operator_bounds(self):
        for active, new in ((False, "TBW2"), (True, "TBY2")):
            raw = sample(active=active)
            tag = raw[:4]
            adjusted = raw.replace(tag, new).replace(tag.lower(), new.lower())
            validate(adjusted, active=active, timed=True)
            with self.assertRaises(ValueError):
                validate(raw, active=active, timed=True)
            with self.assertRaises(ValueError):
                validate(adjusted, active=active)
            bad = adjusted.replace("rail=18,sd=8,", "rail=18,sd=4294967303,", 1)
            with self.assertRaises(ValueError):
                validate(bad, active=active, timed=True)

    def test_both_orders(self):
        for tokens in ((1,), (6, 7), (9, 2, 1), (31928, 21661, 25, 7), (3, 6, 8, 12)):
            a, b = [validate(sample(tokens, active=x), active=x) for x in (True, False)]
            self.assertEqual(a["waves"], b["waves"])
            self.assertEqual(a["placement"], b["placement"])
            for i, (early, control) in enumerate(zip(a["phases"], b["phases"])):
                if i:
                    left, right = early.pop("pages"), control.pop("pages")
                    self.assertEqual(left["before"], right["after"])
                    self.assertEqual((left["after"], right["before"]), (0, 0))
                self.assertEqual(early, control)

    def test_wrong_schedule_or_missing_evidence(self):
        for active in (False, True):
            raw = sample(active=active)
            tag = raw[:4]
            row = next(s for s in raw.splitlines() if ",PAGES,i=2," in s)
            wrong = sample(active=not active)
            spoof = wrong.replace(wrong[:4], tag).replace(wrong[:4].lower(), tag.lower())
            for field in row.split(",")[2:]:
                key, n = field.split("=")
                changed = row.replace(","+field, f",{key}={int(n)+1}")
                with self.subTest(key=key), self.assertRaises(ValueError):
                    validate(raw.replace(row, changed), active=active)
            for bad in (wrong, spoof, sample(active=active, attention_early=False),
                        raw.replace(row+"\n", ""), raw.replace(row, row+"\n"+row),
                        raw.replace(row, row.replace(tag, "TBJZ")),
                        raw.replace("a=224,b=224", "a=225,b=223"),
                        raw.replace("overlap=307", "overlap=306"), raw.splitlines()[-1]):
                with self.assertRaises(ValueError):
                    validate(bad, active=active)
            with self.assertRaises(ValueError):
                validate(raw, active=active, physical=False)


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
