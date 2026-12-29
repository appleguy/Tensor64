"""Synthetic TBLC captures for aggregate reuse, STOP and handback."""
import unittest
from live_resident_receipt import validate
from test_resident_attention_receipt import sample


def fixture(tokens=(31928, 21661, 25, 7), hits=13):
    replaced = 12*(len(tokens)-1)-hits
    rows = sample(tokens).replace("TBRQ,", "TBLC,").replace("tbrq28", "tblc28").splitlines()
    stages = int(rows[-2].split("stages=")[1].split(",")[0])
    rows[-2] = rows[-2].replace(f"stages={stages}", f"stages={stages-hits}")
    rows.insert(-3, f"TBLC,LIVE,fills={12+replaced},hits={hits},replaced={replaced}")
    return "\n".join(rows)


class LiveResident(unittest.TestCase):
    def test_bounds(self):
        for tokens in ((7,), (4, 1), (32, 6, 7), (4, 6, 9, 13), (31928, 21661, 25, 7)):
            steps = len(tokens)-1
            for hits in range(12*steps+1):
                result = validate(fixture(tokens, hits))
                totals = result["live"]
                self.assertEqual(totals["sd_calls"], result["state"]["stages"])
                self.assertEqual(totals["sd_bytes"], totals["pi_bytes"]-32305664*steps-28672*hits)
                for phase in result["phases"][2:]:
                    lo, hi = phase["live_hit_bounds"]
                    self.assertLessEqual(lo*steps, hits)
                    self.assertGreaterEqual(hi*steps, hits)
                    if steps == 1 or hits in (0, 12*steps):
                        self.assertEqual(phase["sd_calls"], phase["calls"]-692-hits//steps)
                        self.assertEqual(phase["sd_bytes"], phase["pi_bytes"]-32305664-28672*(hits//steps))
                    else:
                        self.assertIsNone(phase["sd_calls"])
                        self.assertIsNone(phase["sd_bytes"])
        self.assertEqual(validate(fixture(hits=34))["phases"][2]["live_hit_bounds"], [10, 12])

    def test_reject(self):
        raw = fixture()
        for a, b in (("tblc28", "tbrq28"), ("fills=35", "fills=34"), ("hits=13", "hits=12"),
                     ("replaced=23", "replaced=24"), ("LIVE,", "FAIL,"), ("stages=8921", "stages=8922"),
                     ("TBLC,OP,", "TBRQ,OP,"), ("release=1", "release=0"), ("drain=1", "drain=0")):
            self.assertIn(a, raw)
            with self.subTest(change=a), self.assertRaises(ValueError):
                validate(raw.replace(a, b, 1))
        rows = raw.splitlines()
        for reject in (rows[:-4]+rows[-3:], rows[:-4]+rows[-4:]*2, rows[:-1],
                       rows[:-5]+[rows[-4], rows[-5]]+rows[-3:], ["TBLC,NO_CART,issued=0"]):
            with self.assertRaises(ValueError):
                validate(reject)
        with self.assertRaises(ValueError):
            validate(raw, physical=False)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
