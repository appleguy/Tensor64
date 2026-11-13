"""Source-only opt-in safety tests; no ROM upload or device access."""
from __future__ import annotations

import sys
from pathlib import Path
import unittest

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(HERE))
import stage_evidence as stage
import build_optin as builder


class EvidenceBuildTest(unittest.TestCase):
    def test_route_and_cpu_classes_stay_bounded(self):
        self.assertEqual(builder.select_classes([],True)[1:],(0,True,"route"))
        self.assertEqual(builder.select_classes(
            ["--g3-evidence-classes=poll,isr"],True)[1:],(3,False,"poll,isr"))
        self.assertEqual(builder.select_classes(
            ["--g3-evidence-classes=softmax,reduce"],True)[1:],(96,False,"softmax,reduce"))
        for raw in (
            ["--g3-evidence-classes=all"],
            ["--g3-evidence-classes=route,poll"],
            ["--g3-evidence-classes=poll,poll"],
            ["--g3-evidence-classes=poll,isr,cache"],
            ["--g3-evidence-classes="],
            ["--g3-evidence-classes=route","--g3-evidence-classes=cache"],
        ):
            with self.subTest(raw=raw), self.assertRaises(SystemExit):
                builder.select_classes(raw,True)
        with self.assertRaises(SystemExit):
            builder.select_classes(["--g3-evidence-classes=route"],False)

    def test_only_optin_source_overrides_and_is_fail_closed(self):
        edge=ROOT/"benchmarks/n64/g3_champ16k_runtime_v1/edge_capture.h"
        raw=edge.read_bytes()
        route=stage.patch_header(raw,route=True,class_mask=0)
        cpu=stage.patch_header(raw,route=False,class_mask=3)
        self.assertEqual(len(raw),18058)
        for out in (route,cpu):
            self.assertIn(b"g3_edge_main[704], g3_edge_irq[192]",out)
            self.assertIn(b"g3_tick_edge_allowed(event)",out)
            self.assertNotIn(b"g3_edge_main[1600]",out)
            with self.assertRaises(ValueError):stage.patch_header(out)
        self.assertIn(b"#define G3TK_ROUTE_DETAIL 1",route)
        self.assertIn(b"#define G3TK_ROUTE_DETAIL 0",cpu)
        self.assertIn(b"#define G3TK_CLASS_MASK 3u",cpu)
        with self.assertRaises(ValueError):stage.patch_header(raw,class_mask=3,route=True)
        with self.assertRaises(ValueError):stage.patch_header(raw,class_mask=0,route=False)
        with self.assertRaises(ValueError):stage.patch_header(raw,class_mask=7,route=False)
        self.assertEqual(edge.read_bytes(),raw)

    def test_route_excludes_duplicated_irq_and_hot_cpu_events(self):
        h=(HERE/"tick_evidence.h").read_text()
        a=h.split("static bool g3_tick_edge_allowed(unsigned event) {",1)[1].split(
            "static unsigned g3_tick_sample_mask",1)[0]
        self.assertIn("case 1: case 66: case 67: case 68",a)
        self.assertIn("case 91: case 92: case 93",a)
        self.assertNotIn("case 2:",a)
        self.assertNotIn("case 65:",a)
        self.assertNotIn("case 90:",a)
        self.assertIn("if (event==83 || event==84)",a)
        self.assertIn("kind==G3TK_POLL || kind==G3TK_CACHE ? 127u",h)
        self.assertIn("kind==G3TK_ISR ? 7u : 15u",h)
        self.assertIn("T64TICK,CONFIG,schema=2",h)

    def test_timed_128_aggregate_after_generated_staging(self):
        s=b"void test(void) {\n        uint32_t t0=TICKS_READ();\n}\n"
        patched=stage.patch_generated_main(s)
        self.assertIn(b"g3_tick_on=(pos>=127);",patched)
        self.assertEqual(patched.count(b"uint32_t t0=TICKS_READ();"),1)
        with self.assertRaises(ValueError):
            stage.patch_generated_main(patched)
        self.assertEqual(s,b"void test(void) {\n        uint32_t t0=TICKS_READ();\n}\n")


if __name__=="__main__":
    unittest.main()
