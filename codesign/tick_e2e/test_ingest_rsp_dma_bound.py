"""Sparse RSP synchronous DMA wrapper-bound parser. No device required."""
from __future__ import annotations
import json
from pathlib import Path
import tempfile
import unittest
from .ingest_rsp_dma_bound import parse


def fixture(phase="input", *, missing=False, ambiguous=False, loss=False,
            scope="call_wall_upper_bound", bad_crc=False):
    lines=[f"T64RSPDMA,META,phase={phase},scope=call_wall_upper_bound,"
           f"schema=1,samples=16,commands_per_sample=2,clock=dp24,ring_depth=1,"
           f"ring_record_bytes=16,mailbox_bytes=128,lost={int(loss)}"]
    for tok in range(0,128,8):
        if missing and tok==8:continue
        idx=tok//8
        for kind in ("K","V"):
            n=8388608 if ambiguous and tok==16 else 100
            lines.append(f"T64RSPDMA,SAMPLE,phase={phase},scope={scope},"
                         f"tok={tok},kind={kind},layer={idx%10},head={(idx//2)%8},"
                         f"half={idx%2},begin=10,end={10+n},delta={n},"
                         f"clock=dp24,device_exclusive=0")
    return "\n".join(lines)+"\n"


def make_physical(root:Path):
    expected=root/"expected-t75.txt"
    lines=[f"{i} {i+1} {i+2} abcd1234 deadbeef deadbeef deadbeef deadbeef 0"
           for i in range(128)]
    expected.write_text("\n".join(lines)+"\n")
    results={
        "passed":True,"physical":True,"synthetic_untrained":False,
        "errors":[],"mismatches":[],
        "runtime_guard":"T64BENCH,G3_MEMORY_GUARD,checks=255,heap=ok,stack=ok",
        "done":"T64BENCH,G3_SUSTAINED_DONE,tokens=128,rdram_highwater_bytes=7590000",
        "tokens":[{"index":str(i),"input":str(i+1),"id":str(i+2),
                   "crc":"abcd1234","total_ticks":"37000000"} for i in range(128)],
    }
    path=root/"result.json";path.write_text(json.dumps(results))
    return path,expected


class DmaBoundTest(unittest.TestCase):
    def test_valid_and_bad_scope(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            physical,expected=make_physical(root)
            p=root/"guest.log"
            for phase in ("input","output"):
                p.write_text(fixture(phase))
                out=parse(p,physical_result=physical,expected_t75=expected,
                          dp_clock_hz=62_500_000,expected_phase=phase)
                self.assertFalse(out["certificate_valid"])
                self.assertIsNone(out["sp_dma_device_exclusive_ms"])
                self.assertEqual(len(out["samples"]),32)
                self.assertEqual(out["samples_by_kind"],{"K":16,"V":16})
                self.assertEqual(out["mean_call_ms"]["K"],.0016)
                self.assertEqual(out["geometry_bytes"]["K"],128 if phase=="input" else 512)
                with self.assertRaisesRegex(ValueError,"phase"):parse(
                    p,physical_result=physical,expected_t75=expected,
                    dp_clock_hz=62_500_000,expected_phase="output" if phase=="input" else "input")
            p.write_text(fixture(scope="device_exclusive"))
            with self.assertRaisesRegex(ValueError,"exclusive device service"):parse(
                p,physical_result=physical,expected_t75=expected,
                dp_clock_hz=62_500_000,expected_phase="input")

    def test_loss_wrap_bad_clock_and_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            physical,expected=make_physical(root)
            p=root/"guest.log"
            for kw,msg in (({"loss":True},"metadata"),
                           ({"missing":True},"sample capture"),
                           ({"ambiguous":True},"wrap")):
                p.write_text(fixture(**kw))
                with self.assertRaisesRegex(ValueError,msg):
                    parse(p,physical_result=physical,expected_t75=expected,
                          dp_clock_hz=62_500_000,expected_phase="input")
            p.write_text(fixture())
            with self.assertRaisesRegex(ValueError,"clock-rate"):
                parse(p,physical_result=physical,expected_t75=expected,
                      dp_clock_hz=60_000_000,expected_phase="input")
            broken=json.loads(physical.read_text())
            broken["done"]=broken["done"].replace("7590000","7599000")
            physical.write_text(json.dumps(broken))
            with self.assertRaisesRegex(ValueError,"RDRAM"):
                parse(p,physical_result=physical,expected_t75=expected,
                      dp_clock_hz=62_500_000,expected_phase="input")


if __name__=="__main__":unittest.main()
