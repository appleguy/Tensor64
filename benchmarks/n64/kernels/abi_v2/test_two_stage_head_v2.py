import pathlib
from benchmarks.n64.kernels.abi_v2 import _build as build
"""HOST-only two-stage head comparison; not an RSP or full-model oracle."""
import ctypes as C
import unittest
import numpy as np
from benchmarks.n64.kernels.abi_v2 import head_scalar_v2 as scalar
from benchmarks.n64.kernels.abi_v2 import test_head_float_selection_v2 as fixture
from benchmarks.n64.kernels.abi_v2 import test_kernel_repairs_v2 as k


def quantize(values):
    """Independent scalar interpretation of the proposed activation boundary."""
    values = [np.float32(x) for x in values]
    if not values or not all(np.isfinite(x) for x in values):
        raise ValueError('invalid activation')
    maximum = max([np.float32(1e-8)] + [abs(x) for x in values])
    scale = np.float32(maximum / np.float32(8191))
    inverse = np.float32(np.float32(1) / scale)
    codes = [int(np.clip(np.rint(np.float32(x * inverse)), -8191, 8191)) for x in values]
    codes += [0] * (-len(codes) % 64)
    sums = [sum(codes[i:i+64]) for i in range(0, len(codes), 64)]
    return scale, np.array(codes, np.int16), np.array(sums, np.int32)


class TwoStage(fixture.FloatHead):
    def test_two_stage_random_and_zero(self):
        self.lib.t64_head_stage_a.argtypes = [C.POINTER(k.Mat), C.POINTER(k.Quant), C.POINTER(C.c_float), C.c_uint]
        self.lib.t64_head_stage_a.restype = C.c_int
        self.lib.t64_quantize_act.argtypes = [C.POINTER(C.c_float), C.c_uint, C.POINTER(k.Quant)]
        self.lib.t64_quantize_act.restype = C.c_bool
        rng = np.random.default_rng(34001)
        for trial in range(12):
            wa = rng.uniform(-.4, .4, (64, 128)).astype(np.float32)
            wb = rng.uniform(-.4, .4, (16, 64)).astype(np.float32)
            if trial == 0: wa.fill(0)
            ma, ca, sa = k.matrix(wa)
            mb, cb, sb = k.matrix(wb)
            acts = rng.integers(-8191, 8192, 128, dtype=np.int16)
            sums = acts.astype(np.int32).reshape(-1, 64).sum(axis=1).astype(np.int32)
            q = k.Quant(k.ptr(acts, C.c_int16), k.ptr(sums, C.c_int32), .003, 128)
            _, intermediate, _ = scalar.head(64, 128, bytes(ca), bytes(sa), acts, q.scale)
            c_intermediate = np.zeros(64, np.float32)
            self.assertEqual(self.lib.t64_head_stage_a(C.byref(ma), C.byref(q), k.ptr(c_intermediate, C.c_float), 64), 0)
            np.testing.assert_array_equal(c_intermediate.view(np.uint32), np.asarray(intermediate).view(np.uint32))
            scale, codes, group_sums = quantize(intermediate)
            c_codes, c_sums = np.empty(64, np.int16), np.empty(1, np.int32)
            cq = k.Quant(k.ptr(c_codes, C.c_int16), k.ptr(c_sums, C.c_int32), 0, 0)
            self.assertTrue(self.lib.t64_quantize_act(k.ptr(c_intermediate, C.c_float), 64, C.byref(cq)))
            self.assertEqual(scale.tobytes(), np.float32(cq.scale).tobytes())
            np.testing.assert_array_equal(codes, c_codes)
            np.testing.assert_array_equal(group_sums, c_sums)
            _, logits, token = scalar.head(16, 64, bytes(cb), bytes(sb), codes, scale)
            actual = np.empty(16, np.float32)
            result = C.c_uint32()
            self.assertEqual(self.lib.t64_head_stage_b(C.byref(mb), C.byref(cq), k.ptr(actual, C.c_float), 16, C.byref(result)), 0)
            np.testing.assert_array_equal(np.asarray(logits).view(np.uint32), actual.view(np.uint32))
            self.assertEqual(token, result.value)


if __name__ == '__main__':
    unittest.main()
