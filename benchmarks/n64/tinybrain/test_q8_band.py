"""Cross-check the RSP export against Tick and the tied Q8_0 embedding."""

import random
import struct
import unittest

from benchmarks.n64.rsp_weight_format_bench import export_q8_band
from benchmarks.n64.tinybrain import verify_q8_band
from codesign.event_sim.q8_head_band import layout


class TiedBand(unittest.TestCase):
    def test_resident_planes_match_tick(self):
        source = export_q8_band.synthetic_q8_0()
        codes, scales = export_q8_band.interleave(source)
        band = layout()
        self.assertEqual(band["shape"], (128, 768))
        self.assertEqual(band["band_bytes"], len(source))
        self.assertEqual(band["weight_bytes"], len(codes))
        self.assertEqual(band["scale_bytes"], 2 * len(scales))
        self.assertEqual(len(codes), band["calls"] * band["dmem"]["weight"][1])
        self.assertEqual(2 * len(scales), band["calls"] * band["scale_bytes_per_call"])
        self.assertEqual(len(source), len(codes) + 2 * len(scales))

    def test_every_embedding_row_round_trips(self):
        # Vary both bytes of the scale, including the sign bit. This is a
        # byte permutation test, so even nonfinite bit patterns must survive.
        source = random.Random(64).randbytes(128 * 24 * 34)
        codes, scale_bits = export_q8_band.interleave(source)
        # Model the target's big-endian uint16_t array independently of the host.
        scales = struct.pack(f">{len(scale_bits)}H", *scale_bits)
        band = layout()
        for group in range(16):
            weights = codes[group * 6144:(group + 1) * 6144]
            halves = scales[group * 384:(group + 1) * 384]
            self.assertEqual(len(weights) + len(halves),
                             band["tied_embedding_interleaved_group_bytes"])
            for lane in range(8):
                row_codes = weights[lane::8]
                row = bytearray()
                for block in range(24):
                    offset = 2 * (8 * block + lane)
                    row.extend(halves[offset:offset + 2][::-1])
                    row.extend(row_codes[32 * block:32 * (block + 1)])
                self.assertEqual(len(row), band["tied_embedding_raw_row_bytes"])
                start = (8 * group + lane) * 816
                self.assertEqual(row, source[start:start + 816], (group, lane))

    def test_export_requires_one_whole_band(self):
        for size in (104447, 104449):
            with self.assertRaises(ValueError):
                export_q8_band.interleave(bytes(size))


class TimingLog(unittest.TestCase):
    @staticmethod
    def capture():
        lines = [f"Q8,BLOCK,lane={i},sum={s},expected={s}"
                 for i, s in enumerate(verify_q8_band.SUMS)]
        lines += ["Q8,BLOCK_END,calls=1,errors=0",
                  "Q8,BAND,calls=48,block_sums=3072,logits=128,errors=0,"
                  "max_float_error=0.05,relative_rms=0.004,integer_winner=80,float_winner=80"]
        for index, arm in enumerate(verify_q8_band.ORDER):
            repack = 10 if arm == "runtime_pack" else 0
            key = f"arm={arm},pass={index}"
            lines += [f"Q8,TIMED_CHECK,{key},calls=48,logits=128,winner=80,errors=0",
                      f"Q8,COUNT,{key},total={7 + repack},quant=1,setup_cache=1,"
                      f"repack_and_wb={repack},sp_in=1,run_wait=1,sp_out=1,reduce=1,winner=1"]
        lines += ["Q8,EXPORT,tiles=48,disk_bytes=104448,code_bytes=98304,"
                  "scale_bytes=6144,sums=3072,errors=0", "Q8,END,pass=1,errors=0"]
        return lines

    def test_arms_and_stage_accounting(self):
        data = verify_q8_band.verify(["Loaded ROM"] + self.capture())
        self.assertEqual(data["runtime_pack"]["totals"], [17, 17])
        self.assertEqual(data["preinterleaved"]["mean_count"]["total"], 7)

    def test_reject_incomplete_mismatched_or_unbalanced_log(self):
        lines = self.capture()
        for bad in (lines[:-1], lines + lines,
                    [s.replace("total=7,", "total=8,") for s in lines],
                    [s.replace("relative_rms=0.004", "relative_rms=nan") for s in lines],
                    [s.replace("quant=1,setup_cache=1", "quant=0,setup_cache=2") for s in lines],
                    [s.replace("repack_and_wb=0,sp_in=1", "repack_and_wb=1,sp_in=0") for s in lines],
                    [s.replace("winner=80", "winner=79") for s in lines],
                    [s.replace("pass=2,", "pass=3,") for s in lines]):
            with self.assertRaises(ValueError):
                verify_q8_band.verify(bad)
