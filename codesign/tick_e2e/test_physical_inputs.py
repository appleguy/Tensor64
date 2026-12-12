"""Mirror tests do not require private captures."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import physical_inputs as p


class PhysicalInputs(unittest.TestCase):
    def test_separation(self):
        self.assertEqual(len(p.CALIBRATION),13)
        self.assertEqual(len(p.HOLDOUT),7)
        self.assertFalse(set(p.CALIBRATION) & set(p.HOLDOUT))
        with self.assertRaises(ValueError):
            p.calibration(p.ARCHIVE/next(iter(p.HOLDOUT)))
        with self.assertRaises(ValueError):
            p.holdout(p.ARCHIVE/next(iter(p.CALIBRATION)))
        with self.assertRaises(ValueError):
            p.holdout(p.ARCHIVE/"../excess")

    def test_mirror(self):
        source=p.ARCHIVE/"case"
        pin={"case": hashlib.sha256(b"body").hexdigest()}
        with TemporaryDirectory() as temp, patch.dict(p.os.environ, T64_TEST_DIR=temp):
            f=Path(temp)/"case"
            with self.assertRaises(FileNotFoundError):
                p._read(source,pin,"T64_TEST_DIR")
            f.write_bytes(b"body")
            self.assertEqual(p._read(source,pin,"T64_TEST_DIR"),"body")
            f.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"digest mismatch"):
                p._read(source,pin,"T64_TEST_DIR")
            f.rename(f.with_name("elsewhere"))
            f.symlink_to(f.with_name("elsewhere"))
            with self.assertRaisesRegex(ValueError,"indirect"):
                p._read(source,pin,"T64_TEST_DIR")
