"""TBLF partial hits, no-hit phase, return to pins and cross-policy rejection."""
import unittest
from fixed_slots_receipt import validate
from live_slots_receipt import validate as live
from test_live_slots_receipt import sample as changing


def sample(tokens=(31928, 21661, 25, 7)):
    return changing(tokens, fixed=True)


class TestFixed(unittest.TestCase):
    def test_pin_through_miss(self):
        for tokens in ((1,), (6, 7), (9, 2, 1), (31928, 21661, 25, 7), (3, 6, 8, 12)):
            r = validate(sample(tokens))
            self.assertEqual(r["media"]["build"], "tblf28")
            self.assertTrue(r["terminal"].startswith("TBLF,END,"))
            self.assertEqual(sum(p["sd_calls"] for p in r["phases"]), r["state"]["stages"])
            for i, p in enumerate(r["phases"][2:], 2):
                x = p["resident_expert"]
                self.assertEqual(x["pin"], r["phases"][1]["resident_expert"]["pin"])
                self.assertEqual((x["fills"], x["fill_bytes"]), (0, 0))
                self.assertEqual(x["hits"], {2: 560, 3: 0, 4: 896}[i])
                self.assertEqual(p["pi_bytes"]-p["sd_bytes"], 32305664+x["hit_bytes"])

    def test_wrong_policy(self):
        raw = sample()
        for bad in (changing(), changing().replace("TBLS,", "TBLF,").replace("tbls28", "tblf28"),
                    raw.replace("TBLF,WAVE", "TBLS,WAVE", 1),
                    raw.replace("prior=012o,next=012o", "prior=012o,next=312o", 1),
                    raw.replace("next=012o", "next=102o", 1), raw.replace("tblf28", "tbls28"),
                    raw.replace("fills=0,hits=560", "fills=336,hits=560")):
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaises(ValueError):
            live(raw.replace("TBLF,", "TBLS,").replace("tblf28", "tbls28"))


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
