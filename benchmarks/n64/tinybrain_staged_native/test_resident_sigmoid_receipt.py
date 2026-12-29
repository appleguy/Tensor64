"""Synthetic TBRS phase, fallback, stop and custody cases."""
import unittest
from resident_sigmoid_receipt import validate
from test_resident_expert_receipt import sample


def fixture(tokens=(31928, 21661, 25, 7)):
    rows = []
    for row in sample(tokens).replace("TBRX,", "TBRS,").replace("tbrx28", "tbrs28").splitlines():
        rows.append(row)
        if row.startswith("TBRS,PROJ,"):
            i = int(row.split(",")[2][2:])
            rows.append(f"TBRS,SIG,i={i},rsp={0 if not i else 1016 if i == 1 else 48},cpu=0,fallback=0")
    return "\n".join(rows)


class Sigmoid(unittest.TestCase):
    def test_paths(self):
        for tokens in ((1,), (4, 7), (4, 9, 1), (2, 11, 3, 0), (31928, 21661, 25, 7)):
            raw = fixture(tokens)
            phases = validate(raw)["phases"]
            self.assertEqual(len(phases), 1+len(tokens))
            self.assertEqual(phases[1]["sigmoid"]["rsp"], 1016)
            mixed = raw.replace("rsp=1016,cpu=0,fallback=0", "rsp=1015,cpu=1,fallback=1")
            self.assertEqual(validate(mixed)["phases"][1]["sigmoid"]["cpu"], 1)

    def test_failures(self):
        raw = fixture()
        for old, new in (("rsp=1016", "rsp=1015"), ("SIG,i=1", "SIG,i=2"),
                         ("fallback=0", "fallback=1"), ("SIG,", "FAIL,"),
                         ("rsp=48,cpu=0", "rsp=47,cpu=1"), ("TBRS,OP", "TBRF,OP"),
                         ("tbrs28", "tbrf28"), ("release=1", "release=0"),
                         ("rsp=48,cpu=0,fallback=0", "rsp=47,cpu=1,fallback=999999999")):
            with self.subTest(change=old), self.assertRaises(ValueError):
                validate(raw.replace(old, new, 1))
        with self.assertRaises(ValueError):
            validate(raw, physical=False)

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
