"""No physical device: synthetic edge/probe fixture, wrap, exactness and fail-close."""
from __future__ import annotations
import json
from pathlib import Path
import tempfile
import unittest

from .ingest_tick_evidence import decode, verify_t75, verify_physical_result
from .vsum_counterfactual import calibrated_report, require_exclusive_prices, shape_delta


def make_log(*, loss=0, wrap=False, no_end=False):
    base=(1<<32)-125 if wrap else 100
    events=[
        (0,91,127,0),
        (10,96,1,0),
        (11,72,1270,0),
        (15,97,1,0),
        (20,1,1270,0),
        (21,118,1,3),
        (25,92,1270,0),
        (30,98,1,0),
        (35,99,1,0),
        (40,67,1270,0),
    ]
    if no_end:
        events=[x for x in events if x[1]!=97]
    lines=[
        "T64TICK,CONFIG,schema=1,timed_tokens=128,detail_positions=126:127,"
        "cp0_hz=46875000,journal_main=1152,journal_irq=320,stamp_calls=20,status_samples=1",
        "T64EDGE,META,timer=0,main=%d,irq=0,lost_main=%d,lost_irq=0" %
        (len(events),loss),
    ]
    for k,name in enumerate((
        "chain_poll_cpu","pi_isr_dispatch_cpu","rsp_submit_cpu",
        "rsp_syncpoint_issue_cpu","rsp_flush_cpu","softmax_quant_cpu",
        "value_ordered_reduce_cpu","rsp_sync_wait_inclusive",
        "expert_q6_convert_cpu","cache_cpu")):
        lines.append(f"T64TICK,SERVICE,kind={k},name={name},calls=1,ticks=50,scope=cpu_software_span")
    for dt,code,idx,detail in events:
        lines.append(f"T64EDGE,EVENT,tick={(base+dt)%(1<<32)},"
                     f"event={code},id={idx},detail={detail},irq=0")
    return "\n".join(lines)+"\n"


class TickEvidenceTest(unittest.TestCase):
    def test_timed_cpu_and_pi_causality(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"capture.log"; p.write_text(make_log(wrap=True))
            spans,x=decode(p)
            self.assertEqual(x["edge_event_count"],10)
            self.assertEqual(x["lost_events"],0)
            self.assertFalse(x["certificate_valid"])
            self.assertIsNone(x["rsp_utilization_percent"])
            self.assertIsNone(x["sp_dma_utilization_percent"])
            self.assertEqual(x["service_classes"][0]["calls"],1)
            self.assertEqual(x["pair_count_by_kind"]["chain_poll_cpu"],1)
            route=[a for a in spans if a["type"]=="route_to_pi_issue"][0]
            self.assertEqual(route["load"],1270)
            self.assertTrue(route["proven_route_publication"])
            self.assertTrue(route["proven_eligibility_at_sample"])
            self.assertIsNone(route["physical_pi_occupancy_ms"])
            cpu=[a for a in spans if a["type"]=="cpu_sample"][0]
            self.assertEqual(cpu["duration_ms"],round(5/46875,6))

    def test_missing_end_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"capture.log"; p.write_text(make_log(no_end=True))
            with self.assertRaisesRegex(ValueError,"truncated service"):
                decode(p)

    def test_overflow_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"capture.log"; p.write_text(make_log(loss=1))
            with self.assertRaisesRegex(ValueError,"lost service events"):
                decode(p)

    def test_128_full_crc_and_guard_gate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            lines=[f"{j} {j+1} {j+2} 12345678 23456789 34567890 456789ab 56789abc 0"
                   for j in range(128)]
            (p/"a").write_text("\n".join(lines)+"\n")
            (p/"b").write_text("\n".join(lines)+"\n")
            (p/"guard.json").write_text('{"checked":255,"passed":255}')
            self.assertTrue(verify_t75(p/"a",p/"b",p/"guard.json")["fully_verified"])
            lines[5]=lines[5].replace("34567890","deadbeef")
            (p/"b").write_text("\n".join(lines)+"\n")
            with self.assertRaisesRegex(ValueError,"mismatch at token 5"):
                verify_t75(p/"a",p/"b",p/"guard.json")

    def test_physical_runner_result_t75_and_ram_guard(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            lines=[f"{j} {j+1} {j+2} abcd1234 deadbeef deadbeef deadbeef deadbeef 0"
                   for j in range(128)]
            # Nine fields are required by the full host oracle.
            lines=[f"{j} {j+1} {j+2} abcd1234 deadbeef deadbeef deadbeef deadbeef 0"
                   for j in range(128)]
            (root/"expected").write_text("\n".join(lines)+"\n")
            tokens=[{"index":str(j),"input":str(j+1),"id":str(j+2),
                     "crc":"abcd1234","total_ticks":"37500000"} for j in range(128)]
            r={"passed":True,"physical":True,"synthetic_untrained":False,
               "errors":[],"mismatches":[],"tokens":tokens,
               "runtime_guard":"T64BENCH,G3_MEMORY_GUARD,checks=255,heap=ok,stack=ok",
               "done":"T64BENCH,G3_SUSTAINED_DONE,tokens=128,rdram_highwater_bytes=7590000"}
            (root/"result.json").write_text(json.dumps(r))
            gate=verify_physical_result(root/"result.json",root/"expected")
            self.assertEqual(gate["rdram_highwater_bytes"],7590000)
            self.assertTrue(gate["fully_verified"])
            r["done"]=r["done"].replace("7590000","7599000")
            (root/"result.json").write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError,"strict"):
                verify_physical_result(root/"result.json",root/"expected")

    def test_vsum_sign_miss_rejects_unknown_prices(self):
        r=calibrated_report()
        self.assertEqual(r["unmodeled_delta_ms"],2.670952)
        geom=shape_delta()
        self.assertEqual(geom["value_body_chunks_off"],geom["value_body_chunks_on"])
        self.assertEqual(geom["value_output_bytes_off"]-geom["value_output_bytes_on"],40960)
        with self.assertRaisesRegex(ValueError,"rsp_command_exclusive_delta_ms"):
            require_exclusive_prices({"cpu_exposed_delta_ms":-0.1})
        self.assertEqual(
            require_exclusive_prices({"cpu_exposed_delta_ms":-0.1,
                                      "rsp_command_exclusive_delta_ms":0.2,
                                      "sp_dma_exclusive_delta_ms":0.3,
                                      "pi_sp_overlap_delta_ms":0.4})["conditional_delta_ms"],
            0.8)


if __name__=="__main__":
    unittest.main()
