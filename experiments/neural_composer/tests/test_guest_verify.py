"""Host tests distinguish completed guest evidence from partial/emulator residue."""
import struct
import unittest
from experiments.neural_composer.n64.guest_verify import verify


def fixture(*,trials=16,mis=0):
    raw=bytearray([255])*32768
    raw[:256]=b"\0"*256
    raw[:8]=b"T64RSPT1"
    struct.pack_into(">4I",raw,8,trials,mis,64,8)
    digest=2166136261
    for b in raw[:24]:
        digest=((digest^b)*16777619)&0xffffffff
    struct.pack_into(">I",raw,24,digest)
    return raw


class GuestContractTests(unittest.TestCase):
    def test_verified_synthetic_save(self):
        result=verify(bytes(fixture()))
        self.assertEqual(result["trials"],16)
        self.assertEqual(result["checked_outputs"],128)
        self.assertEqual(result["mismatches"],0)
        self.assertEqual(result["evidence"],"ARES_GUEST_SRAM")

    def test_reject_incomplete_or_bad_crc(self):
        with self.assertRaises(ValueError):
            verify(bytes(fixture(trials=15)))
        blob=fixture()
        blob[17]^=1
        with self.assertRaises(ValueError):
            verify(bytes(blob))
        with self.assertRaises(ValueError):
            verify(bytes([255])*32768)
        with self.assertRaises(ValueError):
            verify(bytes(fixture()[:255]))

    def test_reject_any_numeric_mismatch(self):
        with self.assertRaises(ValueError):
            verify(bytes(fixture(mis=1)))


if __name__=="__main__":
    unittest.main()
