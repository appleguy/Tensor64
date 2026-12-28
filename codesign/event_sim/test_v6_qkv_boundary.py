"""QKV cart primitives and projection boundary tests without a benchmark tape."""
import gzip
import json
from pathlib import Path
import unittest
from unittest.mock import patch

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

    @staticmethod
    def clock(aligned):
        prep = {"prep":dict(act=20, setup=6)}
        body = dict(evidence="MEASURED-PHYS",rom_zhash=proj.PINS["v6-body-scale"],
                    details=dict(q2b10=prep,o=prep),
                    clocks={k:dict(s=dict(bytes=inv.Q,idle=5000,work_delta=4))
                            for k in ("q2b10","k10b1","o")})
        return proj.calibration(body, long_first=True, qkv_aligned=aligned)

    def test_shipped_placement_and_readers(self):
        from . import v6_early_slates as e
        from .v6_stream_price import hint_landing
        from scripts.test_v6_hint_landing import TARGET, receipt, runner
        panel = hint_landing(runner.logs.verify(TARGET, receipt()))
        host = dict(norm=15,rope_and_kv=7,router=33,residual_norm=20)
        pi = dict(launch=4,join=9,slope=1,after_length=0)
        for aligned in (False, True):
            cal = json.loads(json.dumps(self.clock(aligned), sort_keys=True))
            placement = cal["placement"]
            bases = proj.addresses(placement)
            expected = boundary.aligned(relocate_l0=True) if aligned else boundary.current()
            self.assertEqual(proj.plan(bases),placement)
            if aligned:
                self.assertEqual(placement["origins"],expected)
                self.assertEqual(placement["k2"],expected[0]["K2"])
            else:
                self.assertNotIn("origins",placement)
                self.assertEqual(bases,proj.mapping())
            reads = moved = 0
            for i, packet in enumerate(expected):
                raw = proj.parts(i,bases)
                self.assertEqual({boundary.key(k,b):p[0][0] for k,b,p in raw},packet)
                hint = e.landing_hint(panel,cal,i,"v")
                fragment = hint[0] if hint else None
                if i:
                    self.assertEqual(fragment[2:],raw[16][2][-1])
                    moved += fragment[3]
                    with patch.object(proj,"parts",wraps=proj.parts) as call:
                        prev = dict(layer=i-1,terminal_window=inv.Q+13)
                        self.assertEqual(e.joined.preissue(prev,i,"auto",pi,{},cal),("terminal",13))
                        call.assert_called_once_with(i,bases)
                # A prompt issues every packet once. Decode has Q0 and V0 prejoins after L0.
                prompt = proj.projection(cal,i,lambda n:(4,n,9),2,2,[2]*3,host)
                reads += prompt["stats"]["pi_reads"]
                decode = proj.projection(cal,i,lambda n:(4,n,9),1,1,[1]*3,host,
                                         slots=4,lift=bool(i),landing=fragment)
                self.assertEqual(prompt["stats"]["pi_bytes"],proj.LAYER)
                self.assertEqual(decode["stats"]["pi_bytes"]+decode["stats"]["landed_bytes"]
                                 +bool(i)*inv.Q,proj.LAYER)
            self.assertEqual(reads,458 if aligned else 472)
            self.assertEqual(moved,11*inv.V if aligned else 7*inv.V+4*25600)

    def test_runner_streams_dependencies(self):
        from . import v6_resource_run as runner
        cal = self.clock(True)
        with patch.object(runner.subprocess,"run") as launch:
            runner.remote("prefill",dict(projection_clock=cal),b"")
        data = launch.call_args.kwargs["input"]
        self.assertEqual(len(data)-8,int.from_bytes(data[:8],"little"))
        payload = json.loads(gzip.decompress(data[8:]))
        for module in (inv, proj, boundary):
            self.assertIn(module.__name__,payload["modules"])
        self.assertEqual(payload["inputs"]["projection_clock"]["placement"],cal["placement"])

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
