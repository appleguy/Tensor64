#!/usr/bin/env python3
"""HOST-TEST: full grouped W8 oracle versus direct math, current C and Torch.

Run with the existing Torch environment, CPU only:
  PYTHONDONTWRITEBYTECODE=1 python experiments/quant_sweep/test_w8_grouped_oracle.py -v
No model construction/loading, console, emulator or timing calibration occurs.
The optional private-bank test reads only two saved slabs, never a model.
"""
from __future__ import annotations

import ctypes
import dataclasses
import random
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w8_grouped_oracle as O

ROOT = Path(__file__).resolve().parents[2]
TMP = Path("/Volumes/NVM/AI_Agent_Runtime/tmp")
BANK = Path("/Volumes/NVM/Tensor64-Private/results/falcon-w8/bank/falcon-w8.bank")


def direct(codes, scales, head, acts):
    """Independent matrix math; no LPV, ACC, slice or oracle scale helpers."""
    values = []
    for row, ss in zip(codes, scales):
        if head:
            wide = 256 * sum(a * w for a, w in zip(acts, row))
            raw = wide % (2 ** 32)
            values.append(raw - 2 ** 32 if raw >= 2 ** 31 else raw)
        else:
            total = 0
            for g, scale in enumerate(ss):
                wide = 256 * sum(a * w for a, w in zip(acts[32*g:32*g+32], row[32*g:32*g+32]))
                raw = wide % (2 ** 32)
                d = raw - 2 ** 32 if raw >= 2 ** 31 else raw
                total += (d * scale) // 512
            values.append(total)
    return tuple(values)


class IntegerOracleTests(unittest.TestCase):
    def test_fp32_overflow_converts_to_signed_infinity_but_inputs_reject_it(self):
        for sign in (-1, 1):
            self.assertEqual(O.f32(sign * 1e39), sign * float("inf"))
            with self.assertRaisesRegex(ValueError, "nonfinite activation"):
                O.quantize_activations([sign * 1e39], 2047)
        self.assertEqual(O.f32(3e38), struct.unpack(">f", struct.pack(">f", 3e38))[0])
        self.assertEqual(struct.pack(">f", O.f32(-0.0)), bytes.fromhex("80000000"))

    def test_all_lpv_bytes_and_extreme_accumulator_slices(self):
        for b in range(256):
            expected = (b if b < 128 else b - 256) * 256
            self.assertEqual(O.lpv(b), expected)
        one = O.vmudh_chain([-32768], [-32768])
        two = O.vmudh_chain([-32768, -32768], [-32768, -32768])
        self.assertEqual(one.hi_md, 2 ** 30)
        self.assertEqual(one.vd, 32767)
        self.assertEqual(two.slices, (32768, 0, 0))
        self.assertEqual(two.hi_md, -(2 ** 31))
        self.assertEqual(two.vd, -32768)
        self.assertEqual(two.wrap_steps, 1)
        self.assertTrue(two.final_wrap)

    def test_group_reset_cancellation_and_saturated_vd_is_not_readout(self):
        first = O.vmudh_chain([2047] * 32, [127 * 256] * 32)
        second = O.vmudh_chain([-2047] * 32, [127 * 256] * 32, first)
        self.assertEqual(first.vd, 32767)
        self.assertNotEqual(first.vd, first.hi_md)
        self.assertEqual(second.hi_md, 0)
        self.assertEqual(second.products, 64)
        self.assertEqual(O.vmudh_chain([0] * 32, [32512] * 32).raw_acc48, 0)

    def test_q6_signed_limb_product_floor_and_64bit_reduction(self):
        for d in (-2**31, -2**31+1, -65537, -65536, -513, -512, -511,
                  -257, -256, -1, 0, 1, 255, 256, 511, 512, 65535, 2**31-1):
            for s in (1, 2, 257, 16384, 32766, 32767):
                self.assertEqual(O.q6_scaled(d, s), (d * s) // 512)
        codes = [[127] * 512]
        scales = [[32767] * 16]
        slab = O.pack_w8(codes, [1.0], scales)
        result = O.grouped_gemv(slab, [2047] * 512, 1.0)
        self.assertEqual(result.totals, direct(codes, scales, False, [2047] * 512))
        self.assertGreater(result.totals[0], 2**31)
        self.assertEqual(result.wrapped_readouts, 0)

    def test_negative_half_rounds_per_group_before_reduction(self):
        codes = [[1] + [0] * 31 + [1] + [0] * 31]
        acts = [-1] + [0] * 31 + [-1] + [0] * 31
        result = O.grouped_gemv(O.pack_w8(codes, [1.0], [[1, 1]]), acts, 1.0)
        self.assertEqual(result.totals, (-2,))
        self.assertNotEqual(result.totals[0], (-256 - 256) // 512)

    def test_head_wrap_is_whole_row_and_q15_body_wrap_is_preserved(self):
        codes = [[127] * 64]
        scales = [[32767, 32767]]
        body = O.grouped_gemv(O.pack_w8(codes, [1.0], scales), [2047] * 64, 1.0)
        head = O.grouped_gemv(O.pack_w8(codes, [1.0], scales, head=True), [2047] * 64, 1.0)
        self.assertEqual(body.wrapped_readouts, 0)
        self.assertEqual(head.wrapped_readouts, 1)
        self.assertGreater(body.outputs[0], 0)
        self.assertLess(head.outputs[0], 0)
        self.assertEqual(head.traces[0][-1].products, 64)
        q15 = O.grouped_gemv(O.pack_w8(codes, [1.0], scales), [32767] * 64, 1.0)
        self.assertEqual(q15.totals, direct(codes, scales, False, [32767] * 64))
        self.assertEqual(q15.wrapped_readouts, 2)

    def test_layout_transpose_row_tails_metadata_and_dmem_boundary(self):
        codes = [[(r * 17 + c * 3) % 255 - 127 for c in range(64)] for r in range(9)]
        scales = [[r + 1, r + 17] for r in range(9)]
        slab = O.pack_w8(codes, [1.0] * 9, scales, row_alignment=32)
        acts = list(range(-32, 32))
        dmem = O.stage_tile(slab, 1, 8, acts)
        layout = O.TileLayout()
        self.assertEqual(slab.rows, 32)
        for c in range(32):
            self.assertEqual(dmem[layout.weights + 8*c], codes[8][32+c] & 255)
            self.assertEqual(dmem[layout.weights + 8*c+1:layout.weights + 8*c+8], bytes(7))
            self.assertEqual(struct.unpack_from(">h", dmem, 2*c)[0], acts[32+c])
        self.assertEqual(struct.unpack_from(">H", dmem, layout.scales)[0], 25)
        self.assertEqual(struct.unpack_from(">H", dmem, layout.bases)[0], 0x3c00)
        shifted = O.TileLayout(4096-352, 4096-288, 4096-32, 4096-16)
        a = O.grouped_gemv(slab, acts, 0.125)
        b = O.grouped_gemv(slab, acts, 0.125, layout=shifted)
        self.assertEqual(a, b)
        self.assertEqual(a.totals, direct(codes, scales, False, acts))

    def test_random_shapes_scales_signs_and_raw_minus128(self):
        rng = random.Random(5306)
        for rows, cols in ((1,32), (7,64), (8,128), (9,512), (17,768), (33,1536)):
            codes = [[rng.randint(-128,127) for _ in range(cols)] for _ in range(rows)]
            scales = [[rng.randint(1,32767) for _ in range(cols//32)] for _ in range(rows)]
            acts = [rng.choice((-32768,32767,-2047,2047,-1,0,1)) for _ in range(cols)]
            slab = O.pack_w8(codes, [0.125] * rows, scales, strict_grid=False)
            with self.subTest(rows=rows, cols=cols):
                result = O.grouped_gemv(slab, acts, 0.25, strict_grid=False)
                self.assertEqual(result.totals, direct(codes, scales, False, acts))
                headscales = [[32767] * (cols//32) for _ in range(rows)]
                head = O.pack_w8(codes, [0.125] * rows, headscales, head=True, strict_grid=False)
                self.assertEqual(O.grouped_gemv(head, acts, 0.25, strict_grid=False).totals,
                                 direct(codes, headscales, True, acts))

    def test_invalid_inputs_fail_closed(self):
        base = O.pack_w8([[0] * 64], [1.0], [[1,32767]])
        invalid = [
            dataclasses.replace(base, data=base.data[:-1]),
            dataclasses.replace(base, cols=63),
            dataclasses.replace(base, rows=base.rows+1),
            dataclasses.replace(base, true_rows=base.rows+1),
        ]
        for slab in invalid:
            with self.assertRaises(ValueError):
                O.grouped_gemv(slab, [0] * 64, 1.0)
        for field, offset, value in (
                ("scale0", base.rows*base.cols+2, 0),
                ("scalehi", base.rows*base.cols+2, 32768),
                ("basenan", base.rows*base.cols, 0x7e00),
                ("baseinf", base.rows*base.cols, 0x7c00),
                ("basezero", base.rows*base.cols, 0),
                ("changedbase", base.rows*base.cols+base.rows*4, 0x4000),
                ("paddingmeta", base.rows*base.cols+4, 0x3c00)):
            bad = bytearray(base.data)
            struct.pack_into(">H", bad, offset, value)
            with self.subTest(field=field), self.assertRaises(ValueError):
                dataclasses.replace(base, data=bytes(bad)).validate()
        bad = bytearray(base.data); bad[32] = 1
        with self.assertRaises(ValueError):
            dataclasses.replace(base, data=bytes(bad)).validate()
        with self.assertRaises(ValueError):
            O.pack_w8([[-128] * 32], [1], [[1]])
        for layout in (O.TileLayout(weights=65), O.TileLayout(weights=0),
                       O.TileLayout(bases=4096), O.TileLayout(activations=-16)):
            with self.assertRaises(ValueError):
                O.grouped_gemv(base, [0]*64, 1.0, layout=layout)
        for acts in ([0]*63, [32768]*64, [-32769]*64):
            with self.assertRaises(ValueError):
                O.grouped_gemv(base, acts, 1.0)
        with self.assertRaises(ValueError):
            O.pack_w8([[0]*33], [1], [[1]])

    def test_activation_rounding_clamps_and_zero_profile_difference(self):
        a = O.quantize_activations([1,0.5,-0.5,-1], 3)
        self.assertEqual(a.codes, (3,2,-2,-3))
        self.assertEqual(O.quantize_activations([1,-1], 32767, 4).qmax, 2047)
        research = O.quantize_activations([0]*32, 2047)
        scalar = O.quantize_activations([0]*32, 2047, profile="scalar")
        self.assertEqual(research.codes, scalar.codes)
        self.assertLess(research.scale, scalar.scale)
        self.assertEqual(scalar.scale, 1.0)
        tiny_r = O.quantize_activations([1e-12, -1e-12], 2047)
        tiny_c = O.quantize_activations([1e-12, -1e-12], 2047, profile="scalar")
        self.assertEqual(tiny_r.codes, (0,0))
        self.assertEqual(tiny_c.codes, (2047,-2047))
        for qmax in (0,-1,32768):
            with self.assertRaises(ValueError):
                O.quantize_activations([1], qmax)
        for values in ([float("nan")], [float("inf")], []):
            with self.assertRaises(ValueError):
                O.quantize_activations(values, 2047)


class NativeCParityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory(prefix="w8-oracle-", dir=TMP if TMP.exists() else None)
        lib = Path(cls.temp.name) / "w8.dylib"
        cmd = ["cc", "-shared", "-O2", "-fno-fast-math", "-ffp-contract=off"]
        if sys.platform == "darwin":
            cmd += ["-mcpu=native"]
        cmd += ["-o", str(lib), str(ROOT / "benchmarks/n64/falcon_w8_matrix.c")]
        subprocess.run(cmd, check=True, capture_output=True, text=True)
        cls.dll = ctypes.CDLL(str(lib))
        cls.dll.falcon_w8_gemv.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_uint32,
                                         ctypes.c_void_p, ctypes.c_float, ctypes.c_bool, ctypes.c_void_p]
        cls.dll.falcon_w8_gemv.restype = ctypes.c_bool

    @classmethod
    def tearDownClass(cls):
        cls.temp.cleanup()

    def check_c(self, slab, acts, act_scale, strict=True):
        oracle = O.grouped_gemv(slab, acts, act_scale, strict_grid=strict)
        blob = ctypes.create_string_buffer(slab.data)
        act = (ctypes.c_int16 * len(acts))(*acts)
        out = (ctypes.c_float * slab.rows)()
        # Current C validates every padded head row as a live head row. Its bank
        # head has no partial rows; testing row-tail heads below uses an unpadded slab.
        self.assertTrue(self.dll.falcon_w8_gemv(blob, slab.rows, slab.cols, act,
                                               act_scale, slab.head, out))
        for r, expected in enumerate(oracle.outputs):
            self.assertEqual(struct.pack(">f", out[r]), struct.pack(">f", expected), r)
        return oracle

    def test_current_c_matches_signed_extreme_multigroup_body_and_head(self):
        rng = random.Random(681)
        for head in (False,True):
            for qmax in (2047,32767):
                for cols in (32,64,512,768,1536):
                    rows = 9
                    codes = [[rng.randint(-128,127) for _ in range(cols)] for _ in range(rows)]
                    codes[0] = [127] * cols
                    codes[1] = [-128] * cols
                    scales = [[32767 if head else rng.choice((1,2,513,16384,32767))
                               for _ in range(cols//32)] for _ in range(rows)]
                    slab = O.pack_w8(codes, [0.125] * rows, scales, head=head,
                                     row_alignment=1 if head else 32, strict_grid=False)
                    acts = [qmax] * cols
                    with self.subTest(head=head,qmax=qmax,cols=cols):
                        self.check_c(slab, acts, 0.0009765625, strict=False)

    def test_current_c_fp32_output_overflow_is_signed_infinity(self):
        for head in (False, True):
            for sign in (-1, 1):
                slab = O.pack_w8([[sign * 127] * 32], [65504.0], [[32767]],
                                 head=head, row_alignment=1)
                with self.subTest(head=head, sign=sign):
                    result = self.check_c(slab, [2047] * 32, 3e38)
                    self.assertEqual(result.outputs, (sign * float("inf"),))

    @unittest.skipUnless(BANK.exists(), "private saved bank unavailable")
    def test_complete_saved_mamba_inproj_slab_and_tied_head_slab(self):
        # Independently decode existing bank metadata; no Torch or qcache needed.
        with BANK.open("rb") as stream:
            self.assertEqual(stream.read(8), b"T64FHW01")
            for index, head in ((1,False),(0,True)):
                stream.seek(256 + index * 32)
                rows, cols, sr, count, offset, size, codebytes, true = struct.unpack(">8I", stream.read(32))
                self.assertEqual(rows, sr * count)
                self.assertEqual(codebytes, sr * cols)
                self.assertEqual(size, sr * cols + (cols//32) * sr * 4)
                stream.seek(offset)
                slab = O.PackedW8(stream.read(size), sr, cols, min(sr,true), head)
                acts = [((c * 73 + 17) % 4095) - 2047 for c in range(cols)]
                with self.subTest(bank_entry=index):
                    self.check_c(slab, acts, 0.00048828125)


class ResearchParityTests(unittest.TestCase):
    def test_torch_whole_row_head_contract_with_overflow_and_k512(self):
        try:
            import torch
            import rsp_numerics as R
        except ImportError:
            self.skipTest("existing Torch environment not selected")
        torch.set_num_threads(1)
        for cols in (64, 512):
            codes = [[127] * cols, [-127] * cols,
                     [(c * 19) % 255 - 127 for c in range(cols)]]
            bases = [1.0, 0.125, 0.5]
            scales = [[32767] * (cols // 32) for _ in codes]
            slab = O.pack_w8(codes, bases, scales, head=True)
            qw = R.QWeight(R.FORMATS["w8_lpv_row"],
                           torch.tensor(codes, dtype=torch.float64),
                           torch.tensor(bases, dtype=torch.float64).reshape(3, 1, 1),
                           None, None, cols)
            x = [1.0] * cols if cols == 64 else [(c - 256) / 256 for c in range(cols)]
            for qmax in (2047, 32767):
                with self.subTest(cols=cols, qmax=qmax):
                    a = O.quantize_activations(x, qmax)
                    actual = O.grouped_gemv(slab, a.codes, a.scale)
                    expected = R.rsp_gemv(torch.tensor([x], dtype=torch.float32), qw,
                                          R.Contract(act_qmax=qmax, mac="exact"))[0]
                    torch.testing.assert_close(torch.tensor(actual.outputs), expected,
                                               rtol=1e-6, atol=1e-7)
                    if cols == 64:
                        self.assertGreater(actual.wrapped_readouts, 0)

    def test_torch_activation_and_w8_grouped_contract(self):
        try:
            import torch
            import rsp_numerics as R
        except ImportError:
            self.skipTest("existing Torch environment not selected")
        torch.set_num_threads(1)
        rng = random.Random(593)
        for cols in (32,64,128,512,768):
            rows = 9
            codes = [[rng.randint(-127,127) for _ in range(cols)] for _ in range(rows)]
            bases = [2.0 ** (-r-1) for r in range(rows)]
            scales = [[rng.randint(1,32767) for _ in range(cols//32)] for _ in range(rows)]
            slab = O.pack_w8(codes, bases, scales)
            sc = torch.tensor(scales, dtype=torch.float64).unsqueeze(-1)
            b = torch.tensor(bases, dtype=torch.float64).reshape(rows,1,1)
            qw = R.QWeight(R.FORMATS["w8_g32"], torch.tensor(codes, dtype=torch.float64),
                           b * sc / 32767, b, sc, 32)
            for qmax in (2047,32767):
                x = [rng.uniform(-2,2) for _ in range(cols)]
                x[0:4] = [1,0.5,-0.5,-1]
                a = O.quantize_activations(x, qmax)
                xt = torch.tensor([x], dtype=torch.float32)
                ta, ts = R.quantize_act(xt, qmax)
                self.assertEqual(a.codes, tuple(int(v) for v in ta[0]))
                self.assertEqual(a.scale, float(ts[0,0]))
                actual = O.grouped_gemv(slab, a.codes, a.scale)
                expected = R.rsp_gemv(xt, qw, R.Contract(act_qmax=qmax, mac="exact"))[0]
                torch.testing.assert_close(torch.tensor(actual.outputs), expected, rtol=1e-6, atol=1e-7)


if __name__ == "__main__":
    unittest.main()
