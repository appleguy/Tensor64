"""TBJH wire checks against the shared two-landing diagnostic layout."""
import unittest

from joint_homes_receipt import validate
from joint_placement_receipt import validate as placement
from test_joint_placement_receipt import sample as placed


def sample(tokens=(31928, 21661, 25, 7)):
    return placed(tokens).replace("TBJP,", "TBJH,").replace("tbjp29", "tbjh29")


class TestHomes(unittest.TestCase):
    def test_shared_placement_and_actions(self):
        for tokens in ((1,), (6, 7), (9, 2, 1), (31928, 21661, 25, 7), (3, 6, 8, 12)):
            raw = sample(tokens)
            expected = placement(placed(tokens))
            expected["media"]["build"] = "tbjh29"
            expected["terminal"] = expected["terminal"].replace("TBJP,", "TBJH,")
            self.assertEqual(validate(raw.splitlines()), expected)
            self.assertEqual(validate(raw), expected)

    def test_wrong_build_or_demand(self):
        raw = sample()
        for bad in (placed(), raw.replace("tbjh29", "tbjp29"),
                    raw.replace("TBJH,PLACE", "TBJP,PLACE", 1),
                    raw.replace("ok=1", "ok=0", 1), raw.replace("next=012o", "next=102o", 1),
                    raw.replace("overlap=307", "overlap=306", 1),
                    raw.splitlines()[-1], "TBJH,NO_CART", "TBJH,FAIL"):
            self.assertNotEqual(raw, bad)
            with self.assertRaises(ValueError):
                validate(bad)
        with self.assertRaises(ValueError):
            placement(raw)
        with self.assertRaises(ValueError):
            validate(raw, physical=False)


if __name__ == "__main__":
    unittest.main()

# Author · tensor64-fpga · Codex GPT-6 · 01a2bb63-ac4b-74e3-b440-f0ec5cd9bdcc · trial-r79
