"""SCO-173 regression fixtures against the 2.0.0 HOST numerical ABI.

Each test checks the stated contract and asserts that its historical control
violates the same check. Controls model the original behavior; they are not
claims about physical N64 or complete model execution. See OPERATIONS.md.
"""
import ctypes as C
import types
import unittest

import numpy as np
import torch

from benchmarks.n64.kernels.abi_v2 import ABI_VERSION, _build, export_tile_bits_v2 as ex
from benchmarks.n64.kernels.abi_v2 import engram_strict_export_v2 as strict
from benchmarks.n64.kernels.abi_v2 import head_scalar_v2 as head
from benchmarks.n64.kernels.abi_v2.abi_v2 import route_top1
from benchmarks.n64.kernels.abi_v2 import test_kernel_repairs_v2 as k


class SCO173Cases(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if ABI_VERSION != 2:
            raise AssertionError('this fixture specifies ABI v2')
        src = k.ROOT / 'benchmarks/n64/kernels'
        lib = _build.build_dir() / 'sco173_float_head.dylib'
        _build.run(['cc', '-std=c11', '-O2', '-shared', '-fPIC', '-I', str(src),
                    str(src / 'gemv_i4.c'), str(src / 'norm_quant.c'),
                    str(k.HERE / 'head_argmax_v2_float_candidate.c'), '-o', str(lib)], check=True)
        cls.lib = C.CDLL(str(lib))
        cls.lib.t64_mat_get_code.argtypes = [C.POINTER(k.Mat), C.c_uint, C.c_uint]
        cls.lib.t64_mat_get_code.restype = C.c_int
        cls.lib.t64_quantize_act.argtypes = [C.POINTER(C.c_float), C.c_uint, C.POINTER(k.Quant)]
        cls.lib.t64_quantize_act.restype = C.c_bool
        cls.lib.t64_gemv_i4_q6_checked.argtypes = [C.POINTER(k.Mat), C.POINTER(k.Quant), C.POINTER(C.c_int32)]
        cls.lib.t64_gemv_i4_q6_checked.restype = C.c_int
        cls.lib.t64_head_stage_a.argtypes = [C.POINTER(k.Mat), C.POINTER(k.Quant), C.POINTER(C.c_float), C.c_uint]
        cls.lib.t64_head_stage_a.restype = C.c_int
        cls.lib.t64_head_stage_b.argtypes = [C.POINTER(k.Mat), C.POINTER(k.Quant), C.POINTER(C.c_float), C.c_uint, C.POINTER(C.c_uint32)]
        cls.lib.t64_head_stage_b.restype = C.c_int
        linear = _build.build_dir() / 'sco173_linear.dylib'
        _build.run(['cc', '-std=c11', '-O2', '-shared', str(k.HERE / 'linear_order_v2.c'), '-o', str(linear)], check=True)
        cls.linear_lib = C.CDLL(str(linear))
        cls.linear = cls.linear_lib.sco340_linear
        p = C.POINTER(C.c_float)
        cls.linear.argtypes = [p, p, p, C.c_size_t, C.c_size_t, C.c_size_t, C.c_size_t]
        cls.linear.restype = None

    def rejects_control(self, assertion, control):
        """Prove the *same* positive predicate rejects the labeled control."""
        with self.assertRaises(AssertionError):
            assertion(control)

    def test_engram_floor(self):
        # ABI: floor absmax before /7 for QAT codes; unrepresentable storage rejects.
        row = np.full((1, 64), 1e-9, np.float32)
        model = types.SimpleNamespace(cfg=types.SimpleNamespace(engram_v2={'table_bits': 4}),
                                      named_parameters=lambda: [('engram.tables.0', torch.from_numpy(row))])
        got = ex.dequant_model_weights(model, 4, scale_format='fp32')['engram.tables.0'].numpy()
        scale = np.float32(np.float32(1e-8) / np.float32(7))
        expected = np.full_like(row, scale)
        check = lambda value: np.testing.assert_array_equal(value, expected)
        check(got)
        old_scale = np.maximum(np.max(np.abs(row)) / np.float32(7), np.float32(1e-8))
        self.rejects_control(check, np.round(row / old_scale) * old_scale)
        with self.assertRaises(ValueError):
            strict.pack_rows_strict(row)

    def test_engram_storage(self):
        # ABI: zero sentinel, reject erased nonzero, FP16 rounding error bounded.
        self.assertEqual(strict.pack_rows_strict(np.zeros((1, 64), np.float32)), bytes([0x88] * 32 + [0, 0]))
        tiny = np.full((1, 64), 1e-10, np.float32)
        def retained(blob):
            self.assertTrue(np.any(ex.unpack_rows_int4_fp16(blob, 1) != 0))
        with self.assertRaises(ValueError):
            strict.pack_rows_strict(tiny)
        self.rejects_control(retained, ex.pack_rows_int4_fp16(tiny))
        for value in (1e-8, 5e-8):
            with self.assertRaises(ValueError):
                strict.pack_rows_strict(np.full((1, 64), value, np.float32))
        row = np.linspace(-.02, .02, 64, dtype=np.float32)[None, :]
        blob = strict.pack_rows_strict(row)
        stored = np.float32(np.frombuffer(blob[-2:], dtype='>f2')[0])
        scale = np.float32(np.max(np.abs(row)) / np.float32(7))
        codes = np.clip(np.rint(row / scale), -8, 7)
        error = np.max(np.abs(ex.unpack_rows_int4_fp16(blob, 1) - codes * scale))
        self.assertLessEqual(float(error), 7 * abs(float(stored) - float(scale)) + 2e-9)

    def test_activation_reciprocal(self):
        # ABI: FP32 reciprocal multiplication, RNE, padded tail and group sums.
        x = np.array([5.990930557250977, 9.916481971740723], np.float32)
        codes, sums = np.empty(64, np.int16), np.empty(1, np.int32)
        q = k.Quant(k.ptr(codes, C.c_int16), k.ptr(sums, C.c_int32), 0, 0)
        self.assertTrue(self.lib.t64_quantize_act(k.ptr(x, C.c_float), len(x), C.byref(q)))
        scale = np.float32(x[1] / np.float32(8191))
        expected = np.rint(x * np.float32(np.float32(1) / scale)).astype(np.int16)
        check = lambda value: np.testing.assert_array_equal(value, expected)
        check(codes[:2])
        self.rejects_control(check, np.rint(x / scale).astype(np.int16))
        self.assertEqual(int(codes[0]), 4948)
        self.assertTrue(np.all(codes[2:] == 0))
        self.assertEqual(int(sums[0]), int(codes.astype(np.int32).sum()))

    def test_short_group(self):
        # ABI: packed row-tile stride follows padded width, not logical width.
        w = np.zeros((16, 128), np.float32); w[8:, 64:80] = .07
        matrix, codes, scales = k.matrix(w)
        expected = ex._decode_code_matrix(bytes(codes), 16, 128)
        actual = np.array([[self.lib.t64_mat_get_code(C.byref(matrix), r, c)
                            for c in range(128)] for r in range(16)])
        check = lambda value: np.testing.assert_array_equal(value, expected)
        check(actual)
        old = k.Mat(16, 80, k.ptr(codes, C.c_uint8), k.ptr(scales, C.c_uint8))
        old_actual = actual.copy()
        old_actual[8, 64] = self.lib.t64_mat_get_code(C.byref(old), 8, 64)
        self.assertEqual(expected[8, 64], 7)
        self.rejects_control(check, old_actual)

    def test_head_overflow(self):
        # ABI: both modes reject overflow and publish no token.
        matrix, codes, scales = k.matrix(np.full((8, 704), -6.99, np.float32))
        acts = np.full(704, 8191, np.int16); sums = np.full(11, 8191 * 64, np.int32)
        q = k.Quant(k.ptr(acts, C.c_int16), k.ptr(sums, C.c_int32), 1, 704)
        scores = np.empty(8, np.int32)
        self.assertEqual(self.lib.t64_gemv_i4_q6_checked(C.byref(matrix), C.byref(q), k.ptr(scores, C.c_int32)), 4)
        for materialize in (False, True):
            logits = np.full(8, -123, np.float32); token = C.c_uint32(0)
            status = self.lib.t64_head_stage_b(C.byref(matrix), C.byref(q), k.ptr(logits, C.c_float) if materialize else None, 8, C.byref(token))
            check = lambda result: self.assertEqual(result, (4, 2**32 - 1))
            check((status, token.value))
            # Historical head narrowed overflow and returned a token.
            self.rejects_control(check, (0, 0))
        with self.assertRaises(OverflowError):
            head.head(8, 704, bytes(codes), bytes(scales), acts, 1)

    def test_signed_zero(self):
        # ABI: integer weight code zero decodes as positive FP32 zero.
        w = np.zeros((8, 64), np.float32); w[0, 0], w[0, 1] = .07, -.001
        got = ex.unpack_tiles(ex.pack_tiles(w, scale_format='q15'), 8, 64, 'q15')
        check = lambda value: self.assertEqual(np.float32(value).view(np.uint32), 0)
        check(got[0, 1])
        scale = ex.tile_scales_f32(w, 4)[0, 0]
        control = (np.clip(np.round(w / scale), -8, 7) * scale)[0, 1]
        self.rejects_control(check, control)

    def test_bmm_layout(self):
        # ABI: contiguous [expert,out,K], separate ascending-K FP32 operations.
        x = np.array([[[1e20, -1e20, 3]]], np.float32)
        w = np.ones((1, 1, 3), np.float32); out = np.empty((1, 1, 1), np.float32)
        self.linear(k.ptr(x, C.c_float), k.ptr(w, C.c_float), k.ptr(out, C.c_float), 1, 1, 1, 3)
        check = lambda value: self.assertEqual(np.float32(value).view(np.uint32), np.float32(3).view(np.uint32))
        check(out[0, 0, 0])
        # A backend accumulation order is not a defined ABI, and can differ.
        reversed_sum = np.float32(np.float32(np.float32(3) + np.float32(-1e20)) + np.float32(1e20))
        self.rejects_control(check, reversed_sum)
        # Reproduce the original singleton layout sensitivity without importing
        # the source-guarded v1 runner or asserting a backend-specific result.
        generator = torch.Generator().manual_seed(173)
        weights = torch.randn((10, 1280, 512), generator=generator).transpose(1, 2)
        inputs = torch.randn((10, 1, 512), generator=generator)
        contiguous = weights.contiguous()
        self.assertTrue(torch.equal(weights, contiguous))
        self.assertNotEqual(weights.stride(), contiguous.stride())
        self.assertFalse(torch.equal(torch.bmm(inputs, weights), torch.bmm(inputs, contiguous)))

    def test_scale_route(self):
        # ABI: direct Q15 then dynamic lowest-ID top-1; margins do not force routes.
        w = np.zeros((8, 64), np.float32); w[:, 0] = .3
        fp32_scale = ex.tile_scales_f32(w, 4)[0, 0]
        reference = np.float32(7) * fp32_scale
        decoded = ex.unpack_tiles(ex.pack_tiles(w, scale_format='q15'), 8, 64, 'q15')[0, 0]
        mid = np.float32((float(reference) + float(decoded)) / 2)
        ref_id, ref_margin = route_top1([0, np.float32(reference - mid)])
        got_id, got_margin = route_top1([0, np.float32(decoded - mid)])
        self.assertNotEqual(ref_id, got_id)
        self.assertGreater(ref_margin, 0); self.assertGreater(got_margin, 0)
        check = lambda value: self.assertEqual(value, got_id)
        check(route_top1([0, np.float32(decoded - mid)])[0])
        self.rejects_control(check, ref_id)  # v1 FP32-scale route

    def test_router_tie(self):
        # ABI: equal finite logits choose the lowest expert ID.
        check = lambda value: self.assertEqual(value, (0, 0.0))
        check(route_top1([1, 1, 1]))
        # V1 did not specify a tie rule; an allowed non-lowest choice is a
        # counterexample, not a claim that this host's torch.topk returns 2.
        self.rejects_control(check, (2, 0.0))
        with self.assertRaises(ValueError): route_top1([float('nan'), 1])

    def test_rank_head_tie(self):
        # ABI: stage A then requantize; stage B compares rounded FP32 logits.
        wa = np.zeros((64, 64), np.float32)
        ma, ca, sa = k.matrix(wa)
        acts = np.ones(64, np.int16); sums = np.array([64], np.int32)
        qa = k.Quant(k.ptr(acts, C.c_int16), k.ptr(sums, C.c_int32), 1, 64)
        intermediate = np.empty(64, np.float32)
        self.assertEqual(self.lib.t64_head_stage_a(C.byref(ma), C.byref(qa), k.ptr(intermediate, C.c_float), 64), 0)
        self.assertTrue(np.all(intermediate == 0))
        ac = np.empty(64, np.int16); su = np.empty(1, np.int32)
        qb = k.Quant(k.ptr(ac, C.c_int16), k.ptr(su, C.c_int32), 0, 0)
        self.assertTrue(self.lib.t64_quantize_act(k.ptr(intermediate, C.c_float), 64, C.byref(qb)))
        mb, cb, sb = k.matrix(np.full((8, 64), .05, np.float32))
        for materialize in (False, True):
            logits = np.empty(8, np.float32); token = C.c_uint32()
            self.assertEqual(self.lib.t64_head_stage_b(C.byref(mb), C.byref(qb), k.ptr(logits, C.c_float) if materialize else None, 8, C.byref(token)), 0)
            self.assertEqual(token.value, 0)
        # The original equal-row v1 fixture passed. This additional control
        # distinguishes the former integer-score candidate, not that fixture.
        w = np.full((8, 128), .9999, np.float32); w[:, :64] = np.float32(7/32768); w[0, 0] = np.float32(6/32768)
        m, c, s = k.matrix(w); a = np.full(128, 8191, np.int16); a[:64] = 0; a[:3] = 512
        sums = np.array([1536, 8191*64], np.int32); q = k.Quant(k.ptr(a, C.c_int16), k.ptr(sums, C.c_int32), 1, 128)
        scores, logits, winner = head.head(8, 128, bytes(c), bytes(s), a, 1)
        self.assertTrue(all(v == logits[0] for v in logits))
        check = lambda value: self.assertEqual(value, 0)
        check(winner)
        for materialize in (False, True):
            out = np.empty(8, np.float32); token = C.c_uint32()
            self.assertEqual(self.lib.t64_head_stage_b(C.byref(m), C.byref(q), k.ptr(out, C.c_float) if materialize else None, 8, C.byref(token)), 0)
            check(token.value)
        self.rejects_control(check, int(np.argmax(scores)))

    def test_double_round(self):
        # ABI: FP32 scale directly to Q15 RNE; bridge remains diagnostic.
        w = np.full((8, 64), .7, np.float32)
        direct = ex.pack_tiles(w, scale_format='q15')
        bridge = ex.bridge_fp16_blob_to_q15(ex.pack_tiles(w), 8, 64)
        self.assertEqual(direct[:-2], bridge[:-2])
        check = lambda value: self.assertEqual(int.from_bytes(value[-2:], 'big'), 3277)
        check(direct)
        self.assertEqual(int.from_bytes(bridge[-2:], 'big'), 3276)
        self.rejects_control(check, bridge)


if __name__ == '__main__':
    unittest.main()
