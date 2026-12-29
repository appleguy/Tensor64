"""Down-only policy change with common active gate/up and fixed experts."""
import unittest
from down_ahead_receipt import validate
from test_ahead_receipt import sample as gate_sample


def sample(tokens=(31928, 21661, 25, 7), *, active=True):
    tag = "TBDH" if active else "TBDG"
    rows = gate_sample(tokens).replace("TBAH,", tag+",").replace("tbah28", tag.lower()+"28").splitlines()
    # Redistribute mock wall and SD clocks from REST to DOWN.
    for j, row in enumerate(rows):
        if ",OP,i=0," in row:
            continue
        if ",op=0," in row:
            parts = row.split(",")
            for index in (4, 7, 8):
                key, value = parts[index].split("=")
                parts[index] = f"{key}={int(value)-(10 if key=='wall' else 1)}"
            rows[j] = ",".join(parts)
        if ",op=7," in row:
            rows[j] = row.replace("wall=1,", "wall=11,").replace("rail=0,sd=0,", "rail=1,sd=1,")
    for i, hits in enumerate((0, 20, 0, 32)[:len(tokens)], 1):
        batches, fills = (150, 32) if i == 1 else (48, 0)
        eligible = (batches-hits-fills)*11
        posts = eligible if active else 0
        tick = int(active)
        rows.insert(-3, f"{tag},DOWN,i={i},cold={batches},hit={hits*11},fill={fills*11},"
                    f"tail={batches},serial={eligible-posts},submit={posts},claim={posts},"
                    f"release={batches*12},busy=0,ready={posts},issue={tick},project=6,"
                    f"sample={tick},busy_window=0,wait={tick},window={4*tick}")
    return "\n".join(rows)


class TestDownAhead(unittest.TestCase):
    def test_both(self):
        for tokens in ((1,), (6, 7), (9, 2, 1), (31928, 21661, 25, 7), (3, 6, 8, 12)):
            for active in (True, False):
                raw = sample(tokens, active=active)
                r = validate(raw.splitlines(), active=active)
                self.assertEqual(r, validate(raw))
                self.assertEqual(r["media"]["build"], "tbdh28" if active else "tbdg28")
                self.assertEqual(r["terminal"], raw.splitlines()[-1])
                key = "submit" if active else "serial"
                self.assertEqual([p["down_ahead"][key] for p in r["phases"][1:]],
                                 [1298, 308, 528, 176][:len(tokens)])
                self.assertEqual([p["ahead"]["submit"] for p in r["phases"][1:]],
                                 [1770, 420, 720, 240][:len(tokens)])
                with self.assertRaises(ValueError):
                    validate(raw, active=not active)

    def test_reject(self):
        raw = sample()
        for old, new in (("TBDH,DOWN", "TBDG,DOWN"), ("DOWN,i=1", "DOWN,i=2"),
                         ("release=1800", "release=2400"), ("claim=308", "claim=420"),
                         ("wait=1,", "wait=2,"), ("project=6,", "project=9,"),
                         ("submit=1770", "submit=0"), ("ready=308", "ready=307")):
            self.assertIn(old, raw)
            with self.subTest(old=old), self.assertRaises(ValueError):
                validate(raw.replace(old, new, 1))
        for bad in (gate_sample(), raw.splitlines()[-1], raw.replace("TBDH", "TBDG").replace("tbdh28", "tbdg28"),
                    sample(active=False).replace("serial=308,", "serial=0,")):
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaises(ValueError):
            validate(raw, physical=False)


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
