"""Probe parser rejects ring loss, DP wrap ambiguity and fabricated occupancy."""
from __future__ import annotations
import json
from pathlib import Path
import tempfile
import unittest
from .ingest_rsp_command_stamp import parse


def synthetic(*,missing=False,wrap=False,loss=False):
    lines=["T64RSPCMD,META,schema=1,samples=16,commands_per_sample=2,"
           "clock=dp24,ring_depth=1,ring_record_bytes=16,mailbox_bytes=128,"
           f"lost={1 if loss else 0}"]
    for token in range(0,128,8):
        if missing and token==8: continue
        idx=token//8
        for kind in ("K","V"):
            begin=(1<<24)-50 if wrap else 100
            end=(begin+100)&((1<<24)-1)
            lines.append(f"T64RSPCMD,SAMPLE,tok={token},kind={kind},layer={idx%10},"
                         f"head={(idx//2)%8},half={idx%2},"
                         f"begin={begin},end={end},delta=100,clock=dp24,device_exclusive=0")
    return "\n".join(lines)+"\n"


class StampParseTest(unittest.TestCase):
    def test_16_paired_host_sparse_commands(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"guest.log";p.write_text(synthetic(wrap=True))
            r=parse(p,dp_clock_hz=62_500_000)
            self.assertEqual(len(r["samples"]),32)
            self.assertFalse(r["certified"])
            self.assertIsNone(r["sp_dma_exclusive_ms"])
            self.assertIsNone(r["rsp_exclusive_ms"])
            self.assertEqual(r["means_ms_inclusive"]["K"],0.0016)
            self.assertFalse(r["verification"]["fully_verified"])

    def test_malformed_null_and_ambiguous_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"guest.log";p.write_text(synthetic(missing=True))
            with self.assertRaisesRegex(ValueError,"sample count"):parse(p,dp_clock_hz=62_500_000)
            p.write_text(synthetic(loss=True))
            with self.assertRaisesRegex(ValueError,"version/shape/loss"):parse(p,dp_clock_hz=62_500_000)
            p.write_text(synthetic())
            with self.assertRaisesRegex(ValueError,"rate"):parse(p,dp_clock_hz=0)
            p.write_text(synthetic().replace("delta=100","delta=8388608",1))
            with self.assertRaisesRegex(ValueError,"wrap"):parse(p,dp_clock_hz=62_500_000)


if __name__=="__main__":unittest.main()
