import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import ctypes
import pathlib
import subprocess
import tempfile
import unittest

import torch
import torch.nn.functional as F


class HostCAttentionTest(unittest.TestCase):
    def test_positions_chunks_and_error_publication(self):
        source = pathlib.Path(__file__).with_name('attention_host_c_v2.c')
        with build.TemporaryDirectory() as directory:
            library = pathlib.Path(directory) / 'attention.dylib'
            build.run(['cc', '-shared', '-O2', '-fno-fast-math', '-ffp-contract=off',
                            str(source), '-o', str(library)], check=True)
            fn = ctypes.CDLL(str(library)).attention_host_c
            dp, ip = ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_int64)
            fn.argtypes = [dp, dp, dp, ip, ip] + [ctypes.c_size_t]*5 + [dp]
            fn.restype = ctypes.c_int
            generator = torch.Generator().manual_seed(340)
            q, k, v = [torch.randn(shape, generator=generator, dtype=torch.float64)
                       for shape in ((4, 7, 8), (2, 7, 8), (2, 7, 8))]
            positions = [0, 2, 4, 7, 8, 12, 15]
            def doubles(t):
                data = t.contiguous().flatten().tolist()
                return (ctypes.c_double * len(data))(*data)
            for start, end in ((0, 7), (0, 2), (2, 5), (5, 7), (6, 7)):
                query, key, value = q[:, start:end], k[:, :end], v[:, :end]
                qpos, kpos = positions[start:end], positions[:end]
                out = (ctypes.c_double * (4*(end-start)*8))()
                status = fn(doubles(query), doubles(key), doubles(value),
                            (ctypes.c_int64*len(qpos))(*qpos), (ctypes.c_int64*len(kpos))(*kpos),
                            4, 2, end-start, end, 8, out)
                self.assertEqual(status, 0)
                mask = torch.tensor([[x <= y for x in kpos] for y in qpos])
                expected = F.scaled_dot_product_attention(query, key.repeat_interleave(2, 0),
                                                          value.repeat_interleave(2, 0), attn_mask=mask)
                actual = torch.tensor(list(out), dtype=torch.float64).reshape(expected.shape)
                torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
            # An invalid later query must not publish the earlier computed row.
            out = (ctypes.c_double * 2)(17, 19)
            x = (ctypes.c_double * 2)(1, 1)
            self.assertEqual(fn(x, x, x, (ctypes.c_int64*2)(1, 0),
                                (ctypes.c_int64*2)(1, 2), 1, 1, 2, 2, 1, out), -1)
            self.assertEqual(list(out), [17, 19])


if __name__ == '__main__':
    unittest.main()
