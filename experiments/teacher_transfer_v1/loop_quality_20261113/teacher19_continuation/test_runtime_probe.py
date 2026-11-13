import unittest
import runtime_probe as p

class RuntimeProbeTest(unittest.TestCase):
    def test_original_baseline_is_not_a_gpu_or_byte_identity_claim(self):
        self.assertEqual(p.mismatches(dict(p.BASELINE), p.ABI, '12.6'), [])

    def test_missing_version_and_host_abi_fail_closed(self):
        versions = dict(p.BASELINE, torch=None, numpy='2.5.4')
        self.assertEqual(set(p.mismatches(versions, 'cp314-win_amd64', None)),
                         {'torch', 'numpy', 'SOABI', 'torch_cuda_build'})

    def test_each_dependency_is_independently_checked(self):
        for name in p.BASELINE:
            with self.subTest(name=name):
                v = dict(p.BASELINE); del v[name]
                self.assertEqual(p.mismatches(v, p.ABI, '12.6'), [name])

if __name__ == '__main__':
    unittest.main()
