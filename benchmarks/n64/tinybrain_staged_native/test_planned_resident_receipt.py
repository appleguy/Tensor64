"""Check the TBPR identity, demand counts, stopping rule and handback."""
import unittest

from planned_resident_receipt import validate
from test_resident_expert_receipt import sample


def fixture(tokens=(31928, 21661, 25, 7)):
    return sample(tokens).replace("TBRX,", "TBPR,").replace("tbrx28", "tbpr28")


class PlannedResident(unittest.TestCase):
    def test_series(self):
        for tokens in ((1,), (7,), (3, 1), (4, 0, 7), (8, 9, 10, 11), (31928, 21661, 25, 7)):
            with self.subTest(tokens=tokens):
                rows = fixture(tokens).splitlines()
                result = validate(rows)
                self.assertEqual(result["terminal"], rows[-1])
                self.assertEqual(result["media"]["build"], "tbpr28")
                phases = result["phases"]
                self.assertEqual(phases[1]["resident_expert"]["fills"], 840)
                self.assertEqual(sum(p["sd_calls"] for p in phases), result["state"]["stages"])
                self.assertEqual([(p["input"], p["output"]) for p in phases[2:]],
                                 list(zip(tokens, tokens[1:])))

    def test_reject(self):
        raw = fixture()
        for a, b in (("tbpr28", "tbrf28"), ("fills=840", "fills=839"), ("pin=7", "pin=0"),
                     ("hits=840", "hits=839"), ("ready=384", "ready=383"),
                     ("TBPR,OP,", "TBRF,OP,"), ("t2=25", "t2=7"), ("release=1", "release=0"),
                     ("drain=1", "drain=0"), ("TBPR,IDS,", "TBPR,FAIL,error=1\nTBPR,IDS,")):
            with self.subTest(change=a), self.assertRaises(ValueError):
                validate(raw.replace(a, b, 1))
        for bad in ("TBPR,NO_CART,issued=0", raw.splitlines()[-1], raw + "\n" + raw,
                    raw.replace("TBPR,", "TBRF,").replace("tbpr28", "tbrf28")):
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaises(ValueError):
            validate(raw, physical=False)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
