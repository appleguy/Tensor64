import unittest
from codesign.numerics_v1.gpu_qat_job import render


class TestJob(unittest.TestCase):
    def test_exact_file_set_and_validation(self):
        names = ('cuda_qat.py', 'shared_qat.py', 'benchmark_cuda_qat.py', 'validate_cuda_qat_log.py')
        files = {n: n.encode() for n in names}
        text = render('E:\\Tensor64\\qat-test', files, ['random-64', 'dev'], ['linear_fp64_ste'], [64], b'dev')
        self.assertIn('validate_cuda_qat_log', text)
        self.assertIn('--require-dev', text)
        self.assertIn('GPU benchmark evidence incomplete', text)
        self.assertEqual(text.count('WriteAllBytes'), 5)
        with self.assertRaises(ValueError): render('E:\\Tensor64\\qat', {'cuda_qat.py': b'x'}, ['dev'], ['m'], [64], b'dev')
        with self.assertRaises(ValueError): render('E:\\Tensor64\\qat', files, ['dev'], ['m'], [64])


if __name__ == '__main__': unittest.main()
