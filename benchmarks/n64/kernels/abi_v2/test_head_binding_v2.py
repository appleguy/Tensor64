import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST synthetic composition; does not execute the complete model or RSP."""
import ctypes as C
import pathlib
import subprocess
import tempfile
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2 import head_binding_v2 as binding
from benchmarks.n64.kernels.abi_v2 import test_kernel_repairs_v2 as k
from benchmarks.n64.kernels.abi_v2.graph_executor_v2 import execute
from benchmarks.n64.kernels.abi_v2.graph_trace_v2 import forward_trace


class HeadBinding(unittest.TestCase):
    def test_two_stages_against_c_and_late_error(self):
        with build.TemporaryDirectory() as tmp:
            src = k.ROOT / 'benchmarks/n64/kernels'
            libpath = pathlib.Path(tmp) / 'head.dylib'
            build.run(['cc', '-std=c11', '-O2', '-shared', '-fPIC',
                            '-ffp-contract=off', '-fno-fast-math', '-I', str(src),
                            str(src/'gemv_i4.c'), str(src/'norm_quant.c'),
                            str(k.HERE/'head_argmax_v2_float_candidate.c'), '-o', str(libpath)], check=True)
            lib = C.CDLL(str(libpath))
            lib.t64_quantize_act.argtypes = [C.POINTER(C.c_float), C.c_uint, C.POINTER(k.Quant)]
            lib.t64_quantize_act.restype = C.c_bool
            lib.t64_head_stage_a.argtypes = [C.POINTER(k.Mat), C.POINTER(k.Quant), C.POINTER(C.c_float), C.c_uint]
            lib.t64_head_stage_b.argtypes = [C.POINTER(k.Mat), C.POINTER(k.Quant), C.POINTER(C.c_float), C.c_uint, C.POINTER(C.c_uint32)]
            rng = np.random.default_rng(34062)
            ma, ca, sa = k.matrix(rng.uniform(-.4, .4, (64, 64)).astype(np.float32))
            mb, cb, sb = k.matrix(rng.uniform(-.4, .4, (16, 64)).astype(np.float32))
            rows = rng.uniform(-1, 1, (4, 64)).astype(np.float32)
            state = {'hidden_bits': rows.view(np.uint32).tolist()}
            stage_a = binding.bind(64, 64, bytes(ca), bytes(sa), final=False)
            stage_b = binding.bind(16, 64, bytes(cb), bytes(sb), final=True)
            actual = stage_b(stage_a(state, None, None), None, None)
            cfg = dict(n_groups=1, n_physical_layers=1, loops_per_group=[1],
                       loops=1, route_mode='per_layer', kv_share_loops=False,
                       use_engram=False, head_rank=2)
            ops = {name: (lambda s, step, identity: s)
                   for name, _, _ in forward_trace(cfg, 'none')}
            ops.update(head_a=stage_a, head_b=stage_b)
            self.assertEqual(execute(cfg, 'none', state, ops), actual)
            for i, row in enumerate(rows):
                def quant(x):
                    acts, sums = np.empty(64, np.int16), np.empty(1, np.int32)
                    q = k.Quant(k.ptr(acts, C.c_int16), k.ptr(sums, C.c_int32), 0, 0)
                    self.assertTrue(lib.t64_quantize_act(k.ptr(x, C.c_float), 64, C.byref(q)))
                    return q, acts, sums
                q, acts, sums = quant(row)
                intermediate = np.empty(64, np.float32)
                self.assertEqual(lib.t64_head_stage_a(C.byref(ma), C.byref(q), k.ptr(intermediate, C.c_float), 64), 0)
                self.assertEqual(actual['head_a_bits'][i], intermediate.view(np.uint32).tolist())
                q, acts, sums = quant(intermediate)
                logits, token = np.empty(16, np.float32), C.c_uint32()
                self.assertEqual(lib.t64_head_stage_b(C.byref(mb), C.byref(q), k.ptr(logits, C.c_float), 16, C.byref(token)), 0)
                self.assertEqual(actual['logit_bits'][i], logits.view(np.uint32).tolist())
                self.assertEqual(actual['token_ids'][i], token.value)
            bad = {'hidden_bits': [state['hidden_bits'][0], [0x7f800000] * 64]}
            with self.assertRaises(ValueError):
                stage_a(bad, None, None)
            self.assertNotIn('head_a_bits', bad)
            self.assertNotIn('head_a_bits', state)


if __name__ == '__main__':
    unittest.main()
