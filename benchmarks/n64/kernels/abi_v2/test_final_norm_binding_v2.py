import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""Synthetic host integration; the middle graph stages are placeholders."""
import ctypes as C
import pathlib
import subprocess
import tempfile
import unittest
import numpy as np

from benchmarks.n64.kernels.abi_v2 import embedding_packed_v2
from benchmarks.n64.kernels.abi_v2 import export_tile_bits_v2
from benchmarks.n64.kernels.abi_v2 import final_norm_binding_v2
from benchmarks.n64.kernels.abi_v2.graph_executor_v2 import execute
from benchmarks.n64.kernels.abi_v2.graph_trace_v2 import forward_trace
from benchmarks.n64.kernels.abi_v2.test_kernel_repairs_v2 import ROOT, HERE


class FinalNormBinding(unittest.TestCase):
    def test_packed_embedding_to_final_norm(self):
        with build.TemporaryDirectory() as directory:
            target = pathlib.Path(directory) / 'norm.dylib'
            build.run(['cc', '-std=c11', '-O2', '-shared', '-fPIC',
                            '-frounding-math', '-ffp-contract=off', '-fno-fast-math',
                            '-I', str(ROOT / 'benchmarks/n64/kernels'),
                            str(HERE / 'norm_quant_integer_sqrt_v2.c'),
                            str(HERE / 'sqrt_f32_v2.c'), '-o', str(target)], check=True)
            rng = np.random.default_rng(34061)
            matrix = rng.uniform(-0.3, 0.3, (16, 64)).astype(np.float32)
            gamma = rng.uniform(0.5, 1.5, 64).astype(np.float32)
            ids = [15, 0, 7, 7]
            blob = export_tile_bits_v2.pack_tiles_q15(matrix)
            state = {'embedding_blob': blob, 'embedding_rows': 16,
                     'embedding_cols': 64, 'input_ids': ids}
            cfg = dict(n_groups=1, n_physical_layers=1, loops_per_group=[1],
                       loops=1, route_mode='per_layer', kv_share_loops=False,
                       use_engram=False, head_rank=2)
            ops = {name: (lambda s, step, identity: s)
                   for name, _, _ in forward_trace(cfg, 'none')}
            ops['input_embedding'] = embedding_packed_v2.input_embedding
            ops['final_norm'] = final_norm_binding_v2.bind(C.CDLL(str(target)), gamma.view(np.uint32).tolist())
            result = execute(cfg, 'none', state, ops)
            # Ascending binary32 operations, matching the candidate contract.
            expected = []
            for row in export_tile_bits_v2.unpack_tiles_q15(blob, 16, 64)[ids]:
                total = np.float32(0)
                for x in row:
                    total = np.float32(total + np.float32(x * x))
                inv = np.float32(np.float32(1) / np.sqrt(np.float32(np.float32(total / np.float32(64)) + np.float32(1e-6))))
                expected.append((np.float32(row * inv) * gamma).astype(np.float32).view(np.uint32).tolist())
            self.assertEqual(result['hidden_bits'], expected)
            self.assertNotIn('hidden_bits', state)
            bad = {'hidden_bits': [result['e0_bits'][0], [0x7f800000] * 64]}
            before = [row[:] for row in bad['hidden_bits']]
            with self.assertRaisesRegex(ValueError, 'rejected'):
                ops['final_norm'](bad, None, None)
            self.assertEqual(bad['hidden_bits'], before)


if __name__ == '__main__':
    unittest.main()
