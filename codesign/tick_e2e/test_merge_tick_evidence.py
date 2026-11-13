"""Complete, disjoint, fail-closed Tick class capture set; host only."""
from __future__ import annotations
import json
from pathlib import Path
import tempfile
import unittest

from .ingest_tick_evidence import KIND_NAMES, SCHEMA
from .merge_tick_evidence import merge


def fixture(root: Path, name: str, mask: int, mode: str) -> Path:
    p=root/(name+".json")
    receipt={
        "schema":SCHEMA,"source_schema":2,
        "detail_mode":mode,"detail_class_mask":mask,
        "lost_events":0,"certificate_valid":False,
        "route_to_pi_intervals":20 if mode=="route" else 0,
        "route_publications":2 if mode=="route" else 0,
        "eligibility_stamps":20 if mode=="route" else 0,
        "retirement_stamps":10 if mode=="route" else 0,
        "verification":{
            "fully_verified":True,"t75_count":128,"guard_checked":255,
            "guard_passed":255,"rdram_highwater_bytes":7588832},
        "service_classes":[{"kind":k,"name":name,"calls":128,
                            "ticks":1280,"ms_per_call":0.0002}
                           for k,name in enumerate(KIND_NAMES)],
        "pair_count_by_kind":{
            name:5 for k,name in enumerate(KIND_NAMES) if mask & (1<<k)},
        "token_wall_ms":789.0,
    }
    p.write_text(json.dumps(receipt))
    return p


class MergeTest(unittest.TestCase):
    def test_complete_six_capture_set_and_no_false_certification(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            inputs=[fixture(root,"route",0,"route")]
            inputs.extend(fixture(root,str(m),m,"cpu")
                          for m in (3,12,48,192,768))
            report=merge(inputs)
            self.assertEqual(report["cpu_class_coverage_mask"],1023)
            self.assertEqual(report["capture_count"],6)
            self.assertEqual(len(report["cpu_class_candidates"]),10)
            self.assertEqual(report["route"]["route_to_pi_intervals"],20)
            self.assertFalse(report["certified"])
            self.assertIsNone(report["sp_dma_exclusive_utilization_percent"])
            self.assertEqual(len(report["captures"]),6)

    def test_incomplete_duplicate_lost_and_guard_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            route=fixture(root,"route",0,"route")
            cpu=[fixture(root,str(m),m,"cpu") for m in (3,12,48,192,768)]
            with self.assertRaisesRegex(ValueError,"incomplete"):
                merge([route,*cpu[:-1]])
            with self.assertRaisesRegex(ValueError,"duplicated"):
                merge([route,*cpu,cpu[0]])
            with self.assertRaisesRegex(ValueError,"exactly one"):
                merge([route,route,*cpu])
            raw=json.loads(route.read_text())
            raw["route_publications"]=0
            route.write_text(json.dumps(raw))
            with self.assertRaisesRegex(ValueError,"no complete issue"):
                merge([route,*cpu])
            raw["route_publications"]=2
            route.write_text(json.dumps(raw))
            data=json.loads(cpu[0].read_text())
            data["lost_events"]=1
            cpu[0].write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,"lost/unproven"):
                merge([route,*cpu])
            data["lost_events"]=0
            data["verification"]["rdram_highwater_bytes"]=7597481
            cpu[0].write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError,"RAM gate"):
                merge([route,*cpu])


if __name__=="__main__":
    unittest.main()
