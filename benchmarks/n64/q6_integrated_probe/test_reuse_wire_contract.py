"""CPU-only tests for explicit A/S versus A/R transfer-ledger contracts."""
import struct
import unittest
import test_probe as fixtures
import verify_capture as v

class ReuseWireTests(unittest.TestCase):
    def reuse_fixture(self):
        raw, oracle = fixtures.fixture(); raw = bytearray(raw)
        for i, key in enumerate(v.expected_cases()):
            phase,rep,f,m,q,cmd,cond = key
            if cond in (1,3,4):
                struct.pack_into('>I', raw, 520+i*864+18*4, q*17)
                struct.pack_into('>I', raw, 520+i*864+20*4, q*(8256+1184*m))
        return fixtures.repair(raw), oracle

    def test_as_default_still_validates(self):
        raw, oracle = fixtures.fixture()
        self.assertEqual(v.parse(raw,oracle)['schedule'],'A_S')

    def test_reuse_requires_explicit_contract_and_labels_R(self):
        raw, oracle = self.reuse_fixture()
        with self.assertRaisesRegex(ValueError,'work ledger'):
            v.parse(raw,oracle)
        parsed=v.parse(raw,oracle,schedule='A_R')
        labels={row['command'] for row in v.summarize(parsed)['medians']}
        self.assertEqual(labels,{'A','R'})
        with self.assertRaisesRegex(ValueError,'unknown Q6 schedule'):
            v.parse(raw,oracle,schedule='other')

    def test_bad_reuse_work_count_rejected_even_after_checksum_repair(self):
        raw, oracle = self.reuse_fixture(); raw=bytearray(raw)
        struct.pack_into('>I',raw,520+18*4,18)
        raw=fixtures.repair(raw)
        with self.assertRaisesRegex(ValueError,'work ledger'):
            v.parse(raw,oracle,schedule='A_R')

if __name__=='__main__': unittest.main()
