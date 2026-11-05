import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST / UNCLEAN: check eight-table concatenation against independent decoding."""
import ctypes as c
import hashlib
import math
from benchmarks.n64.kernels.abi_v2.test_engram_gate_q30_v2 import scalar as gate_scalar
import pathlib
import struct
import subprocess
import tempfile
import unittest
import numpy as np
import torch
from benchmarks.n64.kernels.abi_v2 import projection_scalar_v2 as scalar
from benchmarks.n64.kernels.abi_v2 import test_kernel_repairs_v2 as k
from benchmarks.n64.kernels.abi_v2.test_two_stage_head_v2 import quantize
from benchmarks.n64.kernels.abi_v2 import test_projection_width_candidate_v2 as width
from benchmarks.n64.kernels.abi_v2 import export_tile_bits_v2 as exporter
from benchmarks.n64.kernels.abi_v2.memory_address_scalar_v2 import indices as scalar_indices

HERE = pathlib.Path(__file__).resolve().parent
U = c.c_uint32
P = c.POINTER

class ConcatTest(unittest.TestCase):
    def test_order_and_error_atomicity(self):
        with build.TemporaryDirectory() as td:
            lib = pathlib.Path(td) / 'concat.dylib'
            names = ('engram_address_v2.c', 'engram_context_v2.c', 'engram_lookup_v2.c',
                     'engram_scale_v2.c', 'engram_values_v2.c', 'engram_multipliers_v2.c',
                     'engram_seeded_values_v2.c', 'engram_concat_v2.c')
            build.run(['cc', '-std=c11', '-O2', '-Wall', '-Wextra', '-Werror', '-shared',
                            *(str(HERE / n) for n in names), '-o', str(lib)], check=True)
            fn = c.CDLL(str(lib)).engram_concat_v2
            fn.argtypes = [P(U), c.c_size_t, P(U), c.c_size_t, U, c.c_uint64, P(U),
                           P(P(c.c_uint8)), P(c.c_size_t), P(U), P(c.c_int8), P(c.c_uint16),
                           P(c.c_float), P(c.c_float), P(c.c_float), P(c.c_float)]
            fn.restype = c.c_int
            rng = np.random.default_rng(34078)
            rows = (17, 23); vocab = 16384; n = 13
            blobs = [exporter.pack_rows_int4_fp16(rng.normal(i, 1, (rows[i // 4], 64)).astype(np.float32)) for i in range(8)]
            arrays = [(c.c_uint8 * len(b)).from_buffer_copy(b) for b in blobs]
            tables = (P(c.c_uint8) * 8)(*(c.cast(a, P(c.c_uint8)) for a in arrays))
            lengths = (c.c_size_t * 8)(*(len(b) for b in blobs))
            row_counts = (U * 2)(*rows)
            left = [12, 55]; tokens = rng.integers(0, vocab, size=n).tolist()
            lhs = (U * len(left))(*left); ts = (U * n)(*tokens)
            idx = (U * n)(); codes = (c.c_int8 * (n * 64))(); scales = (c.c_uint16 * n)()
            tmp = (c.c_float * (n * 64))(); vals = (c.c_float * (n * 64))()
            stage = (c.c_float * (n * 512))(); out = (c.c_float * (n * 512))()
            args = (lhs, len(left), ts, n, vocab, 0, row_counts, tables, lengths, idx, codes, scales, tmp, vals, stage, out)
            self.assertEqual(fn(*args), 0)
            indices = [[scalar_indices(left, tokens, o + 2, h, rows[o], vocab) for h in range(4)] for o in range(2)]
            for o in range(2):
                for h in range(4):
                    blob = blobs[o * 4 + h]
                    for i, index in enumerate(indices[o][h]):
                        row = blob[index * 34:(index + 1) * 34]
                        scale = struct.unpack('>e', row[32:])[0]
                        for j in range(64):
                            code = ((row[j // 2] >> (4 * (j % 2))) & 15) - 8
                            self.assertEqual(struct.pack('=f', out[i * 512 + (o * 4 + h) * 64 + j]), struct.pack('=f', code * scale))
            # The preceding byte-level checks bind each value to independently
            # decoded rows; addresses come from the separate scalar implementation.
            src = k.ROOT / 'benchmarks/n64/kernels/norm_quant.c'
            expected_hash = '60f9be76d0fbdf9ec4e88aa390373ca39c34601af8fb22ada1ec7c9e4a77811b'
            self.assertEqual(hashlib.sha256(src.read_bytes()).hexdigest(), expected_hash)
            qlib = pathlib.Path(td) / 'quant.dylib'
            build.run(['cc', '-std=c11', '-O2', '-ffp-contract=off', '-fno-fast-math', '-shared',
                            str(src), '-o', str(qlib)], check=True)
            qfn = c.CDLL(str(qlib)).t64_quantize_act
            qfn.argtypes = [P(c.c_float), c.c_uint, P(k.Quant)]
            qfn.restype = c.c_bool
            gate_lib = pathlib.Path(td) / 'gate.dylib'
            build.run(['cc', '-std=c11', '-O2', '-ffp-contract=off', '-fno-fast-math',
                            '-Wall', '-Wextra', '-Werror', '-dynamiclib',
                            *(str(HERE / name) for name in ('engram_gate_integer_v2.c', 'sigmoid_q30_v2.c', 'router_input_bits_v2.c', 'router_q30_core_v2.c', 'sqrt_f32_v2.c')), '-o', str(gate_lib)], check=True)
            gate_fn = c.CDLL(str(gate_lib)).sco340_engram_gate_integer
            fp = P(c.c_float)
            gate_fn.argtypes = [fp, fp, fp, fp, fp, c.c_size_t, c.c_float, c.c_float, fp, fp, fp]
            gate_fn.restype = c.c_int
            width.Width.setUpClass()
            try:
                ep = width.Width.lib.t64_q6_epilogue
                ep.argtypes = [c.c_int32, c.c_float, P(c.c_float)]
                ep.restype = c.c_bool
                for i in range(n):
                    actual, expected = [], []
                    values = np.asarray(out[i*512:(i+1)*512], dtype=np.float32)
                    expected_scale, expected_codes, expected_sums = quantize(values)
                    acts, sums = np.zeros(512,np.int16), np.zeros(8,np.int32)
                    q = k.Quant(k.ptr(acts,c.c_int16), k.ptr(sums,c.c_int32), 0, 0)
                    self.assertTrue(qfn(k.ptr(values,c.c_float), 512, c.byref(q)))
                    self.assertEqual(np.float32(q.scale).tobytes(), expected_scale.tobytes())
                    np.testing.assert_array_equal(acts, expected_codes)
                    np.testing.assert_array_equal(sums, expected_sums)
                    for _ in range(2):
                        packed = rng.integers(0, 256, 8*512//2, dtype=np.uint8)
                        raw = rng.integers(0, 32768, 8, dtype=np.uint16)
                        scale_bytes = np.frombuffer(raw.astype('>u2').tobytes(), dtype=np.uint8)
                        matrix = k.Mat(8, 512, k.ptr(packed,c.c_uint8), k.ptr(scale_bytes,c.c_uint8))
                        result, scratch = np.zeros(8,np.int32), np.zeros(8,np.int32)
                        self.assertEqual(width.Width.f(c.byref(matrix), c.byref(q), k.ptr(result,c.c_int32), k.ptr(scratch,c.c_int32), 8), 0)
                        ref = scalar.scores(8, 512, bytes(packed), bytes(scale_bytes), expected_codes)
                        self.assertEqual(result.tolist(), ref)
                        projected = np.empty(8, dtype=np.float32)
                        for j, score in enumerate(result):
                            val = c.c_float()
                            self.assertTrue(ep(int(score), q.scale, c.byref(val)))
                            projected[j] = val.value
                        f = np.float32
                        ref_float = np.array([f(f(s) * f(f(q.scale) / f(64))) for s in ref], dtype=f)
                        np.testing.assert_array_equal(projected.view(np.uint32), ref_float.view(np.uint32))
                        actual.append(projected)
                        expected.append(ref_float)
                    x, hg, kg = [rng.normal(size=8).astype(np.float32) for _ in range(3)]
                    scratch, gated = np.empty(8, np.float32), np.empty(8, np.float32)
                    gate = c.c_float()
                    eps, scale = np.float32(1e-6), np.float32(1 / math.sqrt(8))
                    self.assertEqual(gate_fn(*[k.ptr(a, c.c_float) for a in (x, *actual, hg, kg)],
                                             8, eps, scale, k.ptr(scratch, c.c_float),
                                             k.ptr(gated, c.c_float), c.byref(gate)), 0)
                    ref_out, ref_gate = gate_scalar([x, *expected, hg, kg], eps, scale)
                    np.testing.assert_array_equal(gated.view(np.uint32), ref_out.view(np.uint32))
                    self.assertEqual(np.float32(gate.value).view(np.uint32), ref_gate.view(np.uint32))
            finally:
                width.Width.tearDownClass()
            self.assertEqual(hashlib.sha256(src.read_bytes()).hexdigest(), expected_hash)
            out[:] = [123.0] * len(out)
            lengths[7] -= 1
            self.assertNotEqual(fn(*args), 0)
            self.assertTrue(all(v == 123.0 for v in out))

if __name__ == '__main__':
    unittest.main()
