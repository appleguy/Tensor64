"""Keep build, capture, isolation and deployment profiles in agreement."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pi_profile as pi


def receipt(name):
    return {"schema": pi.SCHEMA, "pi": pi.describe(name), "build_id": "unit-" + name}


def row(i, phase="000f0305", restore="03071240"):
    return {"case": "a", "rep": str(i), "phase": phase, "restore": restore}


class PIContractTest(unittest.TestCase):
    manifest = {"cases": [{"name": "a"}], "reps": 2}

    def test_defaults(self):
        self.assertEqual(pi.DEFAULT, "e3fix")
        self.assertEqual(pi.PROFILES[pi.DEFAULT], ("E3fix-ceea59df", (5, 3, 15, 0)))
        self.assertEqual(pi.validate_windows([row(0), row(1)], self.manifest, receipt(pi.DEFAULT)), "e3fix")
        self.assertEqual(pi.deployment_profile(receipt(pi.DEFAULT), "E3fix-ceea59df"), pi.DEFAULT)
        self.assertEqual(pi.validate_windows([row(i, "000f0405") for i in range(2)],
                                             self.manifest, receipt("stock")), "stock")
        self.assertEqual(pi.deployment_profile(receipt("stock"), "stock"), "stock")

    def test_incomplete_wrong_or_duplicate(self):
        for rows in ([], [row(1)], [row(1)] * 2, [row(0), row(1), row(2)], [row(0), row(1, "000f0405")],
                     [row(0, restore="000f0305"), row(1)]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                pi.validate_windows(rows, self.manifest, receipt("e3fix"))

    def test_wrong_or_unknown_device(self):
        for name, installed in [("stock", "E3fix-ceea59df"), ("e3fix", "stock"), ("e3fix", None)]:
            with self.subTest(name=name, installed=installed), self.assertRaises(ValueError):
                pi.deployment_profile(receipt(name), installed)

    def test_receipt_downgrade_or_wrong_build(self):
        old = {"schema": pi.HISTORICAL, "build_id": "old"}
        self.assertEqual(pi.validate_windows([], self.manifest, old), "historical-boot")
        with self.assertRaises(ValueError):
            pi.validate_windows([], self.manifest, old, historical_isolation=True)
        for rec in (dict(receipt("e3fix"), schema=pi.HISTORICAL),
                    dict(receipt("e3fix"), build_id="test-stock"),
                    dict(receipt("e3fix"), pi=dict(pi.describe("e3fix"), dom1=[5, 4, 15, 0]))):
            with self.assertRaises(ValueError):
                pi.validate_windows([row(0), row(1)], self.manifest, rec)

