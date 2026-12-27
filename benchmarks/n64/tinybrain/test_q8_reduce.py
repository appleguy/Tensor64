"""Tests for the Q8_0 tied-head scale inventory and reducer comparison."""

from collections import Counter
import io
import struct
import unittest

from benchmarks.n64.rsp_weight_format_bench import export_q8_band
from benchmarks.n64.tinybrain import q8_scale_profile, test_q8_band, verify_q8_band
from codesign.event_sim.q8_head_reduce import Reducer, compare


class ScaleProfile(unittest.TestCase):
    def test_all_bit_patterns(self):
        counts = q8_scale_profile.classify(Counter(range(65536)))
        self.assertEqual(counts, dict(scales=65536, distinct_patterns=65536,
                                      zero=2, subnormal=2046, normal=61440,
                                      nonfinite=2048, negative_sign=32768,
                                      power_of_two=80))

    def test_actual_fixture_is_dyadic(self):
        fixture = export_q8_band.synthetic_q8_0()
        hist = Counter(h for h, in q8_scale_profile.BLOCK.iter_unpack(fixture))
        counts = q8_scale_profile.classify(hist)
        self.assertEqual(counts["normal"], 3072)
        self.assertEqual(counts["power_of_two"], 3072)
        self.assertEqual(counts["distinct_patterns"], 4)
        self.assertEqual(counts["negative_sign"], 0)

    def test_normal_positive_decode(self):
        for h in range(0x400, 0x7c00):
            (value,) = struct.unpack("<e", struct.pack("<H", h))
            (bits,) = struct.unpack("<I", struct.pack("<f", value))
            self.assertEqual((h << 13) + 0x38000000, bits, hex(h))

    def test_reject_wrong_model(self):
        with self.assertRaises(ValueError):
            q8_scale_profile.profile(io.BytesIO(b"GGUF"))

    def test_export_selection(self):
        self.assertEqual({h for h in range(65536) if export_q8_band.positive_normal(h)},
                         set(range(0x400, 0x7c00)))

    def test_widened_scales_keep_bits_and_charge_both_accesses(self):
        source = export_q8_band.synthetic_q8_0()
        codes, scales = export_q8_band.interleave(source)
        output = io.StringIO()
        export_q8_band.emit_fp32(output, "wide", scales)
        values = [float.fromhex(v[:-1]) for line in output.getvalue().splitlines()[1:-1]
                  for v in line.strip().rstrip(",").split(", ")]
        self.assertEqual(struct.pack(f"<{len(values)}e", *values),
                         struct.pack(f"<{len(scales)}H", *scales))
        compact = compare(Reducer(2, 32 * len(scales)), bands=250)
        wide = compare(Reducer(4, 32 * len(scales)), bands=250)
        for width, report in ((2, compact), (4, wide)):
            payload = len(codes) + width * len(scales)
            self.assertEqual(report["band_bytes"], payload)
            self.assertEqual(report["total_head_pi_bytes"], 250 * payload)
            self.assertEqual(report["embedding_bytes"], payload // 16)
        self.assertEqual(wide["pi_count_per_band"] - compact["pi_count_per_band"], 5838)


class ReducerLog(unittest.TestCase):
    @staticmethod
    def capture():
        old = test_q8_band.TimingLog.capture()
        lines = old[:10] + ["Q8,PREP_COUNT,quant=11,writeback=2,total=13"]
        arms = ("ref_fp16", "live_fp16", "live_pos_fp16", "live_fp32")
        for index, arm in enumerate(arms + arms[::-1]):
            key = f"arm={arm},pass={index}"
            lines += [f"Q8,REDUCE_CHECK,fixture=dyadic,{key},calls=48,logits=128,winner=80,bit_errors=0",
                      f"Q8,REDUCE_COUNT,{key},band_total=12,setup=2,sp_in=2,run_wait=2,"
                      "sp_out=2,reduce=3,winner=1"]
        lines += ["Q8,FINITE_DECODE,patterns=63488,positive_normals=30720,export_values=9216,errors=0"]
        for fixture, winner in (("signed_finite", 83), ("positive_normal", 89)):
            for arm in arms:
                if fixture == "signed_finite" and arm == "live_pos_fp16":
                    continue
                lines += [f"Q8,REDUCE_CHECK,fixture={fixture},arm={arm},pass=0,calls=48,"
                          f"logits=128,winner={winner},bit_errors=0"]
        return lines + old[-2:]

    def test_prep_is_outside_all_eight_bands(self):
        data = verify_q8_band.verify(self.capture())
        self.assertEqual(data["vector_prep"], {"total": 13, "quant": 11, "writeback": 2})
        self.assertEqual(len(data["bands"]), 4)
        for arm in data["bands"].values():
            self.assertEqual(arm["totals"], [12, 12])
            self.assertEqual(arm["mean_count"]["reduce"], 3)

    def test_malformed_reducer_logs(self):
        for before, after in (("band_total=12", "band_total=25"),
                              ("writeback=2", "writeback=4"),
                              ("bit_errors=0", "bit_errors=1"),
                              ("winner=89", "winner=80"),
                              ("63488", "63487"),
                              ("live_pos_fp16", "live_fp16")):
            with self.subTest(change=before), self.assertRaises(ValueError):
                verify_q8_band.verify([s.replace(before, after) for s in self.capture()])
