"""Frequency receipt envelope, field and mask tests."""
import unittest
from test_resident_expert_receipt import sample
from resident_frequency_receipt import validate


class TestFrequency(unittest.TestCase):
    def test_reconcile(self):
        for ids in ((7,), (1,), (99,7), (2,3,4,0), (31928,21661,25,7)):
            raw=sample(ids).replace("TBRX","TBRF").replace("tbrx28","tbrf28")
            result=validate(raw)
            self.assertEqual(result["state"]["stages"],sum(p["sd_calls"] for p in result["phases"]))
            self.assertEqual(result["media"]["build"],"tbrf28")

    def test_reject(self):
        with self.assertRaises(ValueError):
            validate(sample())
        raw=sample().replace("TBRX","TBRF").replace("tbrx28","tbrf28")
        for a,b in (("tbrf28","tbrx28"),("hits=840","hits=839"),("pin=7","pin=0"),
                    ("ready=384","ready=383"),("stop=1","stop=0")):
            with self.assertRaises(ValueError):
                validate(raw.replace(a,b,1))

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-dlq.12.45.24
