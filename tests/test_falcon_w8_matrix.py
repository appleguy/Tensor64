#!/usr/bin/env python3
"""Check real GPTQ bank contents and C W8 GEMV against quant-sweep numerics."""
import ctypes
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/quant_sweep'))
import rsp_numerics as R  # noqa: E402

CACHE = Path('/Volumes/NVM/Tensor64-Private/results/falcon-n64-quant/main/qcache')
BANK = Path('/Volumes/NVM/Tensor64-Private/results/falcon-w8/bank/falcon-w8.bank')


class MatrixTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(4)
        cls.temp = tempfile.TemporaryDirectory(dir='/Volumes/NVM/AI_Agent_Runtime/tmp')
        lib = Path(cls.temp.name) / 'w8.dylib'
        subprocess.run(['cc', '-shared', '-O2', '-fno-fast-math', '-o', str(lib),
                        str(ROOT / 'benchmarks/n64/falcon_w8_matrix.c')], check=True)
        cls.dll = ctypes.CDLL(str(lib))
        cls.dll.falcon_w8_gemv.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                         ctypes.c_void_p, ctypes.c_float, ctypes.c_bool, ctypes.c_void_p]
        cls.dll.falcon_w8_gemv.restype = ctypes.c_bool
        cls.dll.falcon_w8_gemv_dots.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                              ctypes.c_void_p, ctypes.c_float, ctypes.c_bool, ctypes.c_void_p]
        cls.dll.falcon_w8_gemv_dots.restype = ctypes.c_bool
        cls.dll.falcon_w8_gemv_dots_meta.argtypes = cls.dll.falcon_w8_gemv_dots.argtypes
        cls.dll.falcon_w8_gemv_dots_meta.restype = ctypes.c_bool
        cls.dll.falcon_w8_embedding.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                              ctypes.c_uint32, ctypes.c_void_p]
        cls.dll.falcon_w8_embedding.restype = ctypes.c_bool
        cls.dll.falcon_w8_f16_to_f32.argtypes = [ctypes.c_uint16]
        cls.dll.falcon_w8_f16_to_f32.restype = ctypes.c_float
        cls.dll.falcon_w8_f32_to_f16.argtypes = [ctypes.c_float]
        cls.dll.falcon_w8_f32_to_f16.restype = ctypes.c_uint16

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def check_tensor(self, index, name, head):
        q = torch.load(CACHE / name, map_location='cpu', weights_only=False)
        with BANK.open('rb') as f:
            self.assertEqual(f.read(8), b'T64FHW01')
            f.seek(256 + index * 32)
            rows, cols, sr, count, offset, slab_bytes, code_bytes, true_rows = struct.unpack('>8I', f.read(32))
            self.assertEqual(true_rows, q.codes.shape[0])
            self.assertEqual(code_bytes, sr * cols)
            self.assertEqual(rows, sr * count)
            self.assertEqual(slab_bytes, sr * cols + sr * (cols // 32) * 4)
            f.seek(offset)
            full = f.read(slab_bytes)
        groups, n = cols // 32, 8
        codes = np.frombuffer(full[:code_bytes], dtype=np.int8).reshape(groups, sr, 32)[:, :n].copy()
        meta = np.frombuffer(full[code_bytes:], dtype='>u4').reshape(groups, sr)[:, :n].copy()
        np.testing.assert_array_equal(codes.transpose(1, 0, 2).reshape(n, cols), q.codes[:n].numpy())
        scale = (meta >> 16).astype(np.uint16).view(np.float16).astype(np.float64)
        if head:
            np.testing.assert_array_equal(scale, np.broadcast_to(q.scale[:n].numpy().reshape(1, n), (groups, n)))
            np.testing.assert_array_equal(meta & 65535, np.full((groups, n), 32767))
        else:
            np.testing.assert_array_equal(scale, np.broadcast_to(q.base[:n].numpy().reshape(1, n), (groups, n)))
            np.testing.assert_array_equal((meta & 65535).T, q.scode[:n].numpy().reshape(n, groups))
        slab = codes.tobytes() + meta.astype('>u4').tobytes()
        x = torch.linspace(-0.9, 0.8, cols).reshape(1, cols)
        act, a_scale = R.quantize_act(x, 32767)
        a = act.numpy().astype(np.int16)
        result = np.zeros(n, dtype=np.float32)
        blob = ctypes.create_string_buffer(slab)
        self.assertTrue(self.dll.falcon_w8_gemv(blob, n, cols, a.ctypes.data, float(a_scale[0, 0]), head, result.ctypes.data))
        sub = R.QWeight(q.fmt, q.codes[:n], q.scale[:n], None if q.base is None else q.base[:n],
                        None if q.scode is None else q.scode[:n], q.gs)
        expected = R.rsp_gemv(x, sub, R.Contract(mac='exact')).numpy()[0]
        np.testing.assert_allclose(result, expected, rtol=1e-6, atol=1e-7)
        if head:
            emb = np.zeros(cols, dtype=np.float32)
            self.assertTrue(self.dll.falcon_w8_embedding(blob, n, cols, 1, emb.ctypes.data))
            np.testing.assert_array_equal(emb, q.dequant()[1].float().numpy())

    def test_half_roundtrip_and_rounding(self):
        # Exhaust all finite half values and their adjacent FP32 midpoints.
        for bits in range(0x7c00):
            v = np.array([bits], dtype=np.uint16).view(np.float16)[0].astype(np.float32)
            self.assertEqual(self.dll.falcon_w8_f16_to_f32(bits), float(v))
            self.assertEqual(self.dll.falcon_w8_f32_to_f16(float(v)), bits)
            if bits < 0x7bff:
                next_v = np.array([bits + 1], dtype=np.uint16).view(np.float16)[0].astype(np.float32)
                mid = np.float32((float(v) + float(next_v)) / 2.0)
                self.assertEqual(self.dll.falcon_w8_f32_to_f16(float(mid)), bits + (bits & 1))
                self.assertEqual(self.dll.falcon_w8_f32_to_f16(float(-mid)), (bits + (bits & 1)) | 0x8000)

    def test_body(self):
        self.check_tensor(1, 'w8_g32.gptq.model.layers.0.mamba.in_proj.pt', False)

    def test_dots_old_floor_vs_shift_real_slab(self):
        rng = np.random.default_rng(1907)
        with BANK.open('rb') as f:
            f.seek(256 + 32)
            _, cols, rows, _, offset, size, code_bytes, _ = struct.unpack('>8I', f.read(32))
            f.seek(offset)
            slab = f.read(size)
        groups = cols // 32
        meta = np.frombuffer(slab[code_bytes:], dtype='>u4').reshape(groups, rows)
        dots = rng.integers(-(1 << 31), 1 << 31, (groups, rows), dtype=np.int32)
        dots.flat[:10] = [0, 1, -1, 512, -512, 513, -513, 511, -511, -(1 << 31)]
        product = dots.astype(np.int64) * (meta & 65535).astype(np.int64)
        # Original C truncation plus negative-remainder correction versus shift.
        trunc = np.where(product < 0, -((-product) // 512), product // 512)
        old = trunc - ((product < 0) & (product % 512 != 0))
        np.testing.assert_array_equal(old, product >> 9)
        scale = (meta[0] >> 16).astype(np.uint16).view(np.float16).astype(np.float64)
        act_scale = float(np.float32(0.03125))
        expected = (old.sum(axis=0).astype(np.float64) * (2.0 / 32767.0) *
                    (scale * act_scale)).astype(np.float32)
        output = np.empty(rows, dtype=np.float32)
        blob = ctypes.create_string_buffer(slab)
        self.assertTrue(self.dll.falcon_w8_gemv_dots(blob, rows, cols, dots.ctypes.data,
                                                    act_scale, False, output.ctypes.data))
        np.testing.assert_array_equal(output.view(np.uint32), expected.view(np.uint32))
        metadata = ctypes.create_string_buffer(slab[code_bytes:])
        self.assertTrue(self.dll.falcon_w8_gemv_dots_meta(metadata, rows, cols, dots.ctypes.data,
                                                         act_scale, False, output.ctypes.data))
        np.testing.assert_array_equal(output.view(np.uint32), expected.view(np.uint32))
        # A malformed group scale must still be rejected.
        corrupt = bytearray(slab)
        corrupt[code_bytes + rows * 4] ^= 1
        self.assertFalse(self.dll.falcon_w8_gemv_dots(ctypes.create_string_buffer(bytes(corrupt)),
                         rows, cols, dots.ctypes.data, act_scale, False, output.ctypes.data))

    def test_tied_head(self):
        self.check_tensor(0, 'w8_lpv_row.gptq.lm_head.pt', True)


if __name__ == '__main__':
    unittest.main()
