import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
import ctypes
import pathlib
import subprocess
import tempfile
import unittest

import torch

from benchmarks.n64.kernels.abi_v2.embedding_lookup_v2 import input_embedding, lookup
from benchmarks.n64.kernels.abi_v2.graph_executor_v2 import execute
from benchmarks.n64.kernels.abi_v2.graph_trace_v2 import forward_trace

ROOT = pathlib.Path(__file__).resolve().parent


class EmbeddingTests(unittest.TestCase):
    def test_compiled_and_scalar_lookup_and_error_atomicity(self):
        table = [[0x00000000, 0x80000000, 0x3f800000],
                 [0xbf800000, 0x00000001, 0x7f7fffff],
                 [0x40400000, 0x40000000, 0x3f000000]]
        ids = [2, 0, 2, 1]
        with build.TemporaryDirectory() as tmp:
            lib = pathlib.Path(tmp) / 'embedding.dylib'
            build.run(['cc', '-std=c11', '-O2', '-shared', '-o', str(lib),
                            str(ROOT / 'embedding_lookup_v2.c')], check=True)
            fn = ctypes.CDLL(str(lib)).t64_embedding_lookup
            u32, i64, size = ctypes.c_uint32, ctypes.c_int64, ctypes.c_size_t
            fn.argtypes = [ctypes.POINTER(u32), size, size, ctypes.POINTER(i64), size, ctypes.POINTER(u32)]
            fn.restype = ctypes.c_int
            packed = (u32 * 9)(*(v for row in table for v in row))
            tokens = (i64 * len(ids))(*ids)
            out = (u32 * 12)(*([0xdeadbeef] * 12))
            self.assertEqual(fn(packed, 3, 3, tokens, 4, out), 0)
            scalar = lookup(table, ids)
            self.assertEqual(list(out), [v for row in scalar for v in row])
            # The independent tensor reference uses F.embedding.
            weights = torch.tensor(table, dtype=torch.int64).to(torch.int32).view(torch.float32)
            actual = torch.nn.functional.embedding(torch.tensor(ids), weights).view(torch.int32)
            self.assertEqual(actual.to(torch.int64).bitwise_and(0xffffffff).tolist(), scalar)
            bad = (i64 * 2)(0, 3)
            out = (u32 * 6)(*([0xdeadbeef] * 6))
            self.assertNotEqual(fn(packed, 3, 3, bad, 2, out), 0)
            self.assertEqual(list(out), [0xdeadbeef] * 6)

    def test_graph_binding_and_rejections(self):
        state = {'embedding_bits': [[1, 2], [3, 4]], 'input_ids': [1, 0]}
        result = input_embedding(state, None, None)
        self.assertEqual(result['hidden_bits'], [[3, 4], [1, 2]])
        result['hidden_bits'][0][0] = 9
        self.assertEqual(result['e0_bits'][0][0], 3)
        self.assertEqual(state['embedding_bits'][1][0], 3)
        for ids in ([-1], [2], [True]):
            with self.assertRaises(ValueError):
                lookup(state['embedding_bits'], ids)
        with self.assertRaises(ValueError):
            input_embedding({**state, 'head_tied_input': True}, None, None)

    def test_input_binding_through_graph_executor(self):
        cfg = dict(n_groups=1, n_physical_layers=1, loops_per_group=[1],
                   loops=1, route_mode='per_layer', kv_share_loops=False,
                   engram_after_step=0, head_rank=None)
        events = forward_trace(cfg, 'none')
        operations = {name: (lambda state, step, identity: state)
                      for name, _, _ in events}
        operations['input_embedding'] = input_embedding
        initial = {'embedding_bits': [[7, 8], [9, 10]], 'input_ids': [1, 0]}
        result = execute(cfg, 'none', initial, operations)
        self.assertEqual(result['hidden_bits'], [[9, 10], [7, 8]])
        self.assertEqual(result['e0_bits'], result['hidden_bits'])
        self.assertNotIn('hidden_bits', initial)


if __name__ == '__main__':
    unittest.main()
