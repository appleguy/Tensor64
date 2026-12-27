"""Image C recorder protocol and clock-boundary regression tests."""
from pathlib import Path
import json
import tempfile
import unittest

from . import perfetto_n64
from .sc64_trace import parse


def read(text):
    return next(iter(parse(text.splitlines()).values()))


class Trace(unittest.TestCase):
    def test_bustest_legacy_gap_and_address(self):
        data = "TRC,4k_pwd0_vi0,events=36,lost=0,full=0\n"
        data += "TE 4:12:0 1:400:1024 2:75:75" + " 2:247:45" * 31
        data += "\nTE 3:218:1024 1:400:65504"
        c = read(data)
        self.assertEqual(c.tick_ns, 10)
        self.assertEqual(len(c.records()), 36)
        self.assertEqual(c.summary()["bursts"], [dict(
            addr_26_11=1024, strobe_count_16_1=1024, gaps=32, latch_to_end_ns=79500,
            latch_to_first_rd_ns=750, median_pause_ns=450, median_128B_ns=2470)])
        extra = read(data.replace("events=36", "events=37").replace("3:218", "2:48:11 3:218"))
        self.assertNotIn("median_128B_ns", extra.summary()["bursts"][0])

    def test_legacy_truncation_keeps_the_header_and_refuses_export(self):
        c = read("TRC,128k_vi1,events=1033,lost=0,full=0\nTE" + " 2:247:45" * 200)
        self.assertEqual(c.summary()["problems"], ["truncated"])
        self.assertEqual(c.summary()["printed"], 200)
        self.assertEqual(c.control, 0x35)
        self.assertNotIn("last_event_ns", c.summary())
        with self.assertRaisesRegex(ValueError, "truncated"):
            c.records()

    def test_lost_and_full_refuse_export(self):
        for flags in ("lost=1,full=0", "lost=0,full=1", "lost=1,full=1"):
            c = read(f"TRC,probe,control=0x1d,events=1,{flags}\nTE 5:10:3")
            with self.assertRaises(ValueError):
                c.records()

    def test_bad_stream(self):
        header = "TRC,probe,events=1,control=0x15,lost=0,full=0\n"
        for text in ("TE 1:1:1", header + "TE 1:2:3 1:2:3", header + header,
                     header.replace("events=1", "events=2561"),
                     header.replace("control=0x15,", ""), header + "TE 1:8192:1",
                     header + "TE 6:4:0", header + "TE 5:4:0", header + "TE 0:42:1",
                     header + "TE 3:1:65536", header + "TE 2:1:4096",
                     header + "TE 4:2:-1", header.replace("lost=0", "lost=0,lost=0")):
            with self.subTest(text=text), self.assertRaises(ValueError):
                read(text)

    def test_slow_timestamp_still_has_fast_gap_clock(self):
        c = read("TRC,probe,events=4,control=0x1f,lost=0,full=0\n"
                 "TE 0:8176:0 2:0:4095 5:1:13 5:1:0")
        rows = c.records()
        self.assertEqual(rows[-1]["ts_ns"], 8178 * 320)
        self.assertTrue(rows[1]["args"]["saturated"])
        self.assertEqual(rows[1]["args"]["gap_ns"], 40950)
        self.assertTrue(rows[2]["args"]["error"])
        self.assertFalse(rows[2]["args"]["data_busy"])
        self.assertEqual(rows[2]["unit"], "sd")
        self.assertTrue(all(r["dur_ns"] == 0 for r in rows))

    def test_marker_intersection_crosses_count_wrap(self):
        c = read("MARK,on1,tag=0x6101,lo=4294967294,hi=1\n"
                 "TRC,on1,events=3,lost=0,full=0,control=0x15\n"
                 "TE 4:2:0 4:8:24833 4:32:24834\n"
                 "MARK,on1,tag=0x6102,lo=14,hi=16")
        lo, hi = c.alignment(0xfffffff0)
        self.assertLessEqual(lo, hi)
        self.assertEqual(c.records(0xfffffff0)[1]["ts_ns"], (lo + hi) // 2 + 100)
        self.assertEqual(c.records()[1]["args"]["clock"], "local")
        with self.assertRaisesRegex(ValueError, "before"):
            c.records(16)
        c.marks[0x6102] = (1000, 1001)
        with self.assertRaisesRegex(ValueError, "disjoint"):
            c.records(0xfffffff0)
        self.assertIn("alignment_error", c.summary())
        c.marks[77] = (30, 31)
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            c.alignment(0xfffffff0)

    def test_perfetto_records_and_relative_origin(self):
        c = read("TRC,on1,events=2,lost=0,full=0,control=0x15\nTE 1:1:5 3:3:16")
        with self.assertRaisesRegex(ValueError, "brackets"):
            c.records(1)
        model = perfetto_n64.Model()
        model.proc("Cart")
        perfetto_n64.add_fpga_events(model, "Cart", c.records())
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as folder:
            path = Path(folder) / "test.json"
            perfetto_n64.write_json(model, path)
            events = [r for r in json.loads(path.read_text())["traceEvents"] if r["ph"] == "i"]
        self.assertEqual([r["ts"] for r in events], [0.01, 0.04])
        self.assertEqual(events[1]["args"]["strobe_count_16_1"], 16)
        self.assertEqual(events[1]["args"]["src"], "fpga-profiler")
        self.assertEqual([r.name for r in model.slices], ["PI latch", "PI end"])
        self.assertEqual(model.slices[0].proc, "SC64 local · on1")
        perfetto_n64.add_fpga_events(model, "Cart", [
            {"unit": "sd", "ts_ns": 80, "dur_ns": 20},
            {"unit": "usb", "ts_ns": 90, "name": "transfer"}])
        self.assertEqual([(r.proc, r.track) for r in model.slices[-2:]],
                         [("Cart", "SC64 SDRAM/SD"), ("Cart", "USB")])
