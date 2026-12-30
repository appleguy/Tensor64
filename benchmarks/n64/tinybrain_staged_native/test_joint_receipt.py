"""Joint schedule and fixed-slot demand, including cold fill and early STOP."""
import unittest

from joint_receipt import _check, validate
from test_fixed_slots_receipt import sample as fixed


def sample(tokens=(31928, 21661, 25, 7), *, head_grants=2):
    raw = fixed(tokens).replace("TBLF,", "TBJG,").replace("tblf28", "tbjg28")
    rows = raw.splitlines()
    # Independent totals for the synthetic waves. Each warm phase includes
    # a 308-packet resident head. Only nonresident experts contribute SD.
    totals = ((3304, 3068, 3304), (784, 728, 1092), (1344, 1248, 1652), (448, 416, 756))
    for i, (sd, early, pi) in enumerate(totals[:len(tokens)], 1):
        overlap, second = (307, 154) if i > 1 and head_grants == 2 else (0, 0)
        rows.insert(-3, f"TBJG,JOINT,i={i},sd={sd},early={early},ready={sd},pi={pi},"
                    f"overlap={overlap},join={pi},use={pi},release={pi},"
                    f"slot0={pi-second},slot1={second}")
    return "\n".join(rows)


class TestJoint(unittest.TestCase):
    def test_listed_suffix_is_accounted_by_ring(self):
        p = dict(i=2, resident_expert={"bypass": 12}, operators={
            "head": dict(reads=308, chunks=308, sectors=307*128+89, sd=0, copy=0),
        })
        counts = dict(i=2, sd=0, early=0, ready=0, pi=308, overlap=307,
                      join=308, use=308, release=308, slot0=154, slot1=154)
        _check(p, counts, 2, listed=True)
        with self.assertRaisesRegex(ValueError, "inconsistent expert"):
            _check(p, counts, 2)

    def test_stop_and_cap(self):
        for tokens in ((1,), (6, 7), (9, 2, 1), (31928, 21661, 25, 7), (3, 6, 8, 12)):
            raw = sample(tokens)
            r = validate(raw.splitlines())
            self.assertEqual(r, validate(raw))
            self.assertEqual(r["media"]["build"], "tbjg28")
            self.assertEqual(r["terminal"], raw.splitlines()[-1])
            self.assertEqual([p["joint"]["overlap"] for p in r["phases"][1:]],
                             [0] + [307]*(len(tokens)-1))

    def test_grant_is_explicit(self):
        single = sample(head_grants=1)
        self.assertEqual(validate(single, head_grants=1)["phases"][2]["joint"]["slot0"], 1092)
        with self.assertRaises(ValueError):
            validate(single)
        for grants in (0, 1, 3):
            with self.assertRaises(ValueError):
                validate(sample(), head_grants=grants)

    def test_bad_counts_and_order(self):
        raw = sample()
        row = next(s for s in raw.splitlines() if ",JOINT,i=2," in s)
        for part in row.split(",")[2:]:
            key, value = part.split("=")
            changed = row.replace(part, f"{key}={int(value)+1}")
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate(raw.replace(row, changed))
        for bad in (fixed(), raw.splitlines()[-1], raw.replace(row, ""),
                    raw.replace(row, row+"\n"+row), raw.replace(row, row+",extra=1"),
                    raw.replace("TBJG,WAVE", "TBPH,WAVE", 1), raw.replace("tbjg28", "tblf28"),
                    raw.replace("prior=012o,next=012o", "prior=012o,next=312o", 1),
                    raw.replace("JOINT,i=1", "AHEAD,i=1")):
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaises(ValueError):
            validate(raw, physical=False)


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
