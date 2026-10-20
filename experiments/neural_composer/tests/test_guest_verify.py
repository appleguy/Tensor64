"""Host tests distinguish completed guest evidence from partial/emulator residue."""
import struct
import unittest
from experiments.neural_composer.n64.guest_verify import verify, expected, fnv32, RECEIPT_BYTES, RESULT_OFFSET, GUEST_TRIALS, N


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


def verified_v2():
    data=bytearray(32768)
    data[:8]=b"T64RSPT2"
    struct.pack_into(">4I",data,8,GUEST_TRIALS,0,64,8)
    for trial in range(GUEST_TRIALS):
        for lane in range(N):
            struct.pack_into(">i",data,RESULT_OFFSET+trial*N*4+lane*4,
                             expected(trial,lane))
    struct.pack_into(">I",data,24,fnv32(data[:RECEIPT_BYTES]))
    return data


class GuestContractTests(unittest.TestCase):
    def test_verified_synthetic_save(self):
        result=verify(bytes(fixture()))
        self.assertEqual(result["trials"],16)
        self.assertEqual(result["checked_outputs"],128)
        self.assertEqual(result["mismatches"],0)
        self.assertEqual(result["evidence"],"ARES_GUEST_SRAM")
        self.assertFalse(result["independently_checked"])

    def test_independent_v2_outputs(self):
        data=verified_v2()
        r=verify(bytes(data))
        self.assertTrue(r["independently_checked"])
        self.assertEqual((r["trials"],r["checked_outputs"]),(16,128))
        data[RESULT_OFFSET+64] ^= 1
        # Forge a matching FNV checksum: independent dot products still reject.
        struct.pack_into(">I",data,24,0)
        struct.pack_into(">I",data,24,fnv32(data[:RECEIPT_BYTES]))
        with self.assertRaisesRegex(ValueError,"independent host mismatch"):
            verify(bytes(data))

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
