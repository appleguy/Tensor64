import hashlib
import unittest
import zlib

from gen_probe import build_spec, canonical, order, roles
from verify import verify


def transcript(spec):
    digest = hashlib.sha256(canonical(spec)).hexdigest()
    lines = [f"T64CPU,START,schema={spec['schema']},build=test,case_sha={digest},seed={spec['seed']},reps={spec['reps']},cases={len(spec['cases'])},prid=00000b22,memory=8388608,vi_off=1,pi=64:18:7:3,pi_end=64:18:7:3\n"]
    # Kernels are assigned distinct, stable physical addresses in this synthetic transcript.
    pcs = {key: 0x1000 + i * 4096 for i, key in enumerate(spec['kernels'])}
    seq = 0
    for rep in range(spec['reps']):
        for ci in order(rep, len(spec['cases'])):
            case = spec['cases'][ci]
            for role in roles(rep, ci):
                kernel = case[role]
                pc = pcs[kernel] | (0xa0000000 if case['code'] == 'uncached' else 0x80000000)
                value = spec['kernels'][kernel]['expected']
                lines.append(f'T64CPU,SAMPLE,seq={seq},rep={rep},case={ci},role={role},start=4294967290,end=5,ticks=11,value={value},status=1,pc={pc:08x},data=80001000\n')
                seq += 1
    crc = zlib.crc32(''.join(lines).encode())
    lines.append(f'T64CPU,DONE,samples={seq},errors=0,crc32={crc:08x}\n')
    return ''.join(lines).encode()


class VerifyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.spec = build_spec()
        cls.raw = transcript(cls.spec)

    def test_valid_wrap_and_medians(self):
        result = verify(self.raw, self.spec, 'test')
        self.assertEqual(result['samples'], 1008)
        self.assertTrue(all(x['paired_count_ticks']['median'] == 0 for x in result['cases']))

    def test_rejects_corruption_and_missing_rows(self):
        for bad in (self.raw.replace(b'ticks=11', b'ticks=12', 1),
                    self.raw.replace(b'status=1', b'status=0', 1),
                    self.raw.replace(b'pi_end=64:18:7:3', b'pi_end=64:18:7:2', 1),
                    self.raw.replace(b'crc32=', b'crc32=f', 1),
                    self.raw[:-1], self.raw.replace(b'T64CPU,SAMPLE,seq=0', b'T64CPU,SAMPLE,seq=1', 1)):
            with self.subTest(bad=bad[:50]), self.assertRaises(ValueError):
                verify(bad, self.spec, 'test')

    def test_rejects_wrong_build_and_spec(self):
        with self.assertRaises(ValueError):
            verify(self.raw, self.spec, 'other')
        spec = dict(self.spec, seed=self.spec['seed'] + 1)
        with self.assertRaises(ValueError):
            verify(self.raw, spec, 'test')


if __name__ == '__main__':
    unittest.main()
