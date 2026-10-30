import copy
import subprocess
import tempfile
import unittest
from pathlib import Path
import fixture


class FixtureContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = fixture.make_manifest()

    def test_scalar_oracle_matches_existing_c_contract(self):
        header = Path(__file__).resolve().parents[1] / 'q6_integrated_probe'
        source = r'''#include <stdio.h>
#include "q6_contract.h"
int main(void) {
    uint8_t codes[8192], scales[64], output[128];
    int16_t act[512]; int32_t result[32];
    if (fread(codes, 1, sizeof codes, stdin) != sizeof codes) return 1;
    for (int i=0;i<32;i++) t64mp_be16(scales+2*i, 512);
    for (int i=0;i<512;i++) act[i]=(i*173+41)%4093-2046;
    if (!t64mp_oracle(codes, scales, act, result)) return 2;
    for (int i=0;i<32;i++) t64mp_be32(output+4*i, (uint32_t)result[i]);
    return fwrite(output, 1, sizeof output, stdout) != sizeof output;
}
'''
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / 'oracle'
            subprocess.run(['cc', '-x', 'c', '-std=c11', '-O2', '-I', str(header),
                            '-o', str(binary), '-'], input=source.encode(), check=True)
            for key in ((0, 0), (1, 27), (3, 299)):
                data = fixture.payload(*key)
                result = subprocess.run([str(binary)], input=data, capture_output=True, check=True)
                self.assertEqual(result.stdout, fixture.oracle(data))

    def test_full_contract(self):
        self.assertTrue(fixture.validate(self.manifest))

    def test_reject_overlap_and_alias(self):
        m = copy.deepcopy(self.manifest)
        m['tiles'][1]['offset'] = m['tiles'][0]['offset']
        with self.assertRaisesRegex(ValueError, 'overlap'):
            fixture.validate(m, check_oracle=False)
        m = copy.deepcopy(self.manifest)
        m['tiles'][1]['input_sha256'] = m['tiles'][0]['input_sha256']
        with self.assertRaises(ValueError):
            fixture.validate(m, check_oracle=False)

    def test_reject_wrong_route_and_corruption(self):
        m = copy.deepcopy(self.manifest)
        m['traces']['divergent'][0] = m['traces']['divergent'][1]
        with self.assertRaisesRegex(ValueError, 'wrong route'):
            fixture.validate(m, check_oracle=False)
        def corrupt(route, tile):
            data = fixture.payload(route, tile)
            return bytes([data[0] ^ 1]) + data[1:] if (route, tile) == (0, 0) else data
        with self.assertRaisesRegex(ValueError, 'input mismatch'):
            fixture.validate(self.manifest, corrupt, check_oracle=False)

    def test_reject_permutation_with_same_work(self):
        m = copy.deepcopy(self.manifest)
        trace = m['traces']['divergent']
        trace[0], trace[1] = trace[1], trace[0]
        with self.assertRaisesRegex(ValueError, 'trace order mismatch'):
            fixture.validate(m, check_oracle=False)

    def test_reject_output_mutation(self):
        m = copy.deepcopy(self.manifest)
        m['tiles'][0]['output_sha256'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'output mismatch'):
            fixture.validate(m)


if __name__ == '__main__':
    unittest.main()
