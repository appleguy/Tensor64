"""Synthetic TBLS sessions covering full fills, partial carry and full hits."""
import unittest

from live_slots_receipt import validate
from test_resident_attention_receipt import sample as attention


def sample(tokens=(31928, 21661, 25, 7), *, fixed=False):
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    rows, waves = [], []
    # Expected expert counts by phase and format, independent of decoder masks.
    # Each tuple is (filled HALF/Q4, hit HALF/Q4, bypass HALF/Q4).
    counts = (((0, 0), (0, 0), (0, 0)),
              ((18, 14), (0, 0), (57, 61)),
              ((6, 6), (12, 8), (6, 10)),
              ((18, 14), (0, 0), (6, 10)),
              ((0, 0), (18, 14), (6, 10)))
    if fixed:
        counts = (counts[0], counts[1], ((0, 0), (12, 8), (12, 16)),
                  ((0, 0), (0, 0), (24, 24)), counts[4])
    saved = 0
    for row in attention(tokens).replace("TBRQ,", "TBLS,").replace("tbrq28", "tbls28").splitlines():
        if ",IDS," in row:
            rows.extend(waves)
        if ",STATE," in row:
            stages = int(row.split("stages=")[1].split(",")[0])
            row = row.replace(f"stages={stages}", f"stages={stages-saved}")
        rows.append(row)
        if ",QKV," not in row:
            continue
        i = int(row.split("i=")[1].split(",")[0])
        fill, hit, bypass = [28*(a+b) for a, b in counts[i]]
        fb, hb, bb = [784384*a + 686080*b for a, b in counts[i]]
        saved += hit
        rows.append(f"TBLS,EXP,i={i},fills={fill},hits={hit},bypass={bypass},"
                    f"fill_bytes={fb},hit_bytes={hb},bypass_bytes={bb}")
        if not i:
            continue
        for layer in range(12):
            q = 2 if layer in (4, 5, 7, 8) else 3
            slots = ("oooo", "012o", "312o", "klmo", "klmo") if q == 3 else (
                "oooo", "01oo", "21oo", "kloo", "kloo")
            if fixed:
                slots = ("oooo",) + (slots[1],)*4
            if i == 1 and layer < 11:
                n = (14, 13, 12, 14, 12, 13, 14, 13, 12, 14, 15)[layer]
                fan = "".join(digits[92//n + (j < 92 % n)] for j in range(n)).ljust(24, "0")
            else:
                fan = ("0" * (0, 0, 1, 20, 0 if fixed else 20)[i] + "1111").ljust(24, "0")
            waves.append(f"TBLS,WAVE,i={i},l={layer},q={q},prior={slots[i-1]},"
                         f"next={slots[i]},fan={fan}")
    raw = "\n".join(rows)
    return raw.replace("TBLS,", "TBLF,").replace("tbls28", "tblf28") if fixed else raw


class TestSlots(unittest.TestCase):
    def test_stops_and_cap(self):
        for tokens in ((7,), (4, 1), (9, 6, 7), (4, 6, 9, 13), (31928, 21661, 25, 7)):
            r = validate(sample(tokens).splitlines())
            self.assertEqual(len(r["waves"]), 12*len(tokens))
            self.assertEqual(r["media"]["build"], "tbls28")
            self.assertEqual(sum(p["sd_calls"] for p in r["phases"]), r["state"]["stages"])
            for i, p in enumerate(r["phases"]):
                exp = p["resident_expert"]
                self.assertEqual(exp["hits"], (0, 0, 560, 0, 896)[i])
                self.assertEqual(p["pi_bytes"]-p["sd_bytes"],
                                 (32305664 if i >= 2 else 0) + exp["hit_bytes"])
        self.assertEqual(r["waves"][12]["hit"], 6)
        self.assertEqual(r["waves"][24]["pin"], 7 << 20)
        self.assertEqual(r["waves"][36]["bypass"], 1 << 23)

    def test_bad_waves_and_totals(self):
        raw = sample()
        for a, b in (("tbls28", "tbrf28"), ("WAVE,i=1,l=0", "WAVE,i=2,l=0"),
                     ("l=4,q=2", "l=4,q=3"), ("next=012o", "next=0123"),
                     ("next=012o", "next=001o"), ("next=012o", "next=102o"),
                     ("prior=012o", "prior=oooo"), ("next=312o", "next=132o"),
                     ("next=312o", "next=412o"), ("next=klmo", "next=klno"),
                     ("fan=7777", "fan=7776"), ("fan=7777", "fan=6778"),
                     ("hits=560", "hits=532"), ("fills=896", "fills=868"),
                     ("bypass=448", "bypass=420"), ("hit_bytes=0", "hit_bytes=1"),
                     ("EXP,i=1", "EXP,i=0"), ("release=1", "release=0")):
            with self.subTest(a=a, b=b):
                self.assertIn(a, raw)
                with self.assertRaises(ValueError):
                    validate(raw.replace(a, b, 1))
        with self.assertRaises(ValueError):
            validate(raw, physical=False)
        with self.assertRaises(ValueError):
            validate("\n".join(s for s in raw.splitlines() if "WAVE,i=4,l=11," not in s))


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
