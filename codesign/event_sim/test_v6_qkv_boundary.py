"""QKV cart primitives and projection boundary tests without a benchmark tape."""
from pathlib import Path
import unittest

from . import v6_qkv_boundary as boundary
from . import v6_qkv_invalidate as inv
from . import v6_projection as proj


class TestQkvBoundary(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = Path(__file__).resolve().parents[2]/"benchmarks/n64/v6_qkv_train/plan.h"
        cls.template = boundary.guest(source.read_text())

    def test_exact_existing_cuts(self):
        report = boundary.check_map(boundary.current(), self.template)
        self.assertEqual(report["counts"], {k.upper(): v for k, v in proj.plan()["requests"].items()})
        self.assertEqual([x["layer"] for x in report["layers"] if x["common_translation"]],
                         [3, 6, 9])
        self.assertEqual([x["train_lens"] for x in report["layers"]], [24, 24, 23]*4)
        self.assertEqual(report["layers"][1]["split"]["V2"], [[9216,43008], [0,9216]])
        self.assertEqual(report["layers"][2]["split"]["V0"], [[0,26624], [26624,25600]])

    def test_both_aligned_layouts(self):
        for relocate in (False, True):
            proposed = boundary.aligned(relocate_l0=relocate)
            report = boundary.check_map(proposed, self.template)
            self.assertEqual(report["counts"]["O"], 158)
            self.assertEqual(report["total_lens"], 458)
            self.assertEqual(report["spare"], 26112)
            self.assertEqual([x["common_translation"] for x in report["layers"]],
                             [relocate] + [True]*11)
            self.assertTrue(all(len(boundary.parts_at(r)["V0"]) == 1 for r in proposed))
            if not relocate:
                self.assertEqual(proposed[0]["K2"], proj.K2)
            else:
                self.assertEqual(proposed[0]["Q0"], 0x1a00000)
            # Base phases alone must not authorize applying the price to a short or moved O0.
            changed = dict(self.template, O0=[(0x1d02040, 0, inv.Q)])
            other = boundary.check_map(proposed, changed)
            self.assertFalse(any(r["common_translation"] for r in other["layers"]))

    def test_cart_conflicts(self):
        for wrong in (proj.PROGRAM[0], proj.END - 512, proj.RETAIN_END - 512,
                      proj.AFTER_PROGRAM - 64, proj.K2 + 64):
            layout = boundary.aligned()
            layout[0]["O4"] = wrong
            with self.assertRaises(ValueError):
                boundary.check_map(layout, self.template)

    def test_workspace_and_long_prompt_conflict(self):
        regions = boundary.workspace()
        self.assertEqual(regions["slot2"][1], regions["slot0"][0])
        self.assertEqual(regions["slot3"], (0x477ec0, 0x484b40))
        self.assertTrue(0x477680 < regions["slot3"][0] < regions["slot3"][1] < 0x4b7680)
        self.assertEqual(regions["vmap"][0] % 8192, 0)
        self.assertEqual((regions["raw"][0]+16)%8192, 0xd70)
        self.assertLessEqual(regions["raw"][1], 0x5f4000)

    def test_matched_control_and_seam(self):
        # Minimal constructed 12-layer tape, with both live V0 halves represented.
        spans = []
        for i, row in enumerate(boundary.current()):
            def add(name):
                spans.append((len(spans),len(spans)+1,["pi_owner"],f"L{i} {name}"))
            pieces = boundary.parts_at(row)
            if i:
                addr, _, n = pieces["V0"][-1]
                add(f"V0 {n} B · {addr:#x} · W8 issue through clear")
                pieces["V0"] = pieces["V0"][:-1]
            add("shared Q/K preparation")
            for j, (name, cuts) in enumerate(pieces.items()):
                for k, (_, off, n) in enumerate(cuts):
                    for action in ("issue", "join"):
                        add(f"{name} part {k+1}/{len(cuts)} · slot {j%4}+{off} · {n} B {action}")
                if name == "V0" and i == 3:
                    for part in ("0–31", "32–63"):
                        add("V0 × row 0 · reserved landing ordered FP32 rows " + part)
                if name == "O0":
                    continue
                if name == "O1":
                    add("O0 × row 0 · slot 0 exact Q4")
                if name != "V0" or i != 3:
                    if name == "Q1":
                        add("Q0 × row 0 · slot 0 exact Q4")
                    if name != "Q0":
                        add(f"{name} × row 0 · slot {j%4} synthetic")
        trace = dict(id="b01", step=1, live=34, reader="body", spans=spans)
        self.assertEqual(boundary.audit(trace,self.template)["direct"], [3, 6, 9])
        partial = [s for s in spans if not s[-1].endswith("32–63")]
        with self.assertRaisesRegex(ValueError, "V0 half"):
            boundary.audit(dict(trace,spans=partial),self.template)
        missing = [s for s in spans if not s[-1].startswith("L3 O4 part 2/2")]
        with self.assertRaisesRegex(ValueError, "unmatched O4"):
            boundary.audit(dict(trace,spans=missing),self.template)


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.226
