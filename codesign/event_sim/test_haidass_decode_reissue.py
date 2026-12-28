"""Exercise PI reissue at the actual HCG handoff and the forbidden cases."""
from pathlib import Path
import unittest
from . import haidass_decode_reissue as r
from .resource_dag import Task, schedule_tasks


def example(wire=16796, name="l00.gate_up.weight", barrier=None):
    src = {"slab.pi":dict(size=57792, weight=name),
           "next.pi":dict(size=57792, weight="l00.gate_up.weight")}
    work = [Task("next.pi.launch.0", 81, ("cpu","pi")),
            Task("next.pi.wire.0", wire, ("pi",), ("next.pi.launch.0",)),
            Task("slab.rsp", 44555, ("cpu","rsp"), ("next.pi.launch.0",))]
    parent = ("next.pi.wire.0",)
    if barrier == "head":
        work.extend((Task("card", 1800, ("sd",)),
                     Task("stage.head.8192", 94, ("cpu","pi"), ("card",))))
        parent += ("stage.head.8192",)
    if barrier == "reader":
        work.append(Task("release", 0, (), ("slab.rsp",)))
        parent += ("release",)
    if barrier == "service":
        work.append(Task("cpu_output", 100, ("cpu",), ("slab.rsp",)))
        parent += ("cpu_output",)
    work.extend((Task("next.pi.launch.1", 79, ("cpu","pi"), parent),
                 Task("next.pi", 36191, ("pi",), ("next.pi.launch.1",)),
                 Task("consume", 44, ("cpu","rsp"), ("slab.rsp", "next.pi")),
                 Task("sample", 25, ("cpu",), ("consume",))))
    plan = schedule_tasks(work, dict(cpu=1,rsp=1,pi=1,sd=1))
    return r.compile_order(plan,src)


def run(policy, **kwargs):
    parts, moved, counts = r.simulate(example(**kwargs), policy)
    return {s.name:s for s in parts}, moved, counts


class Reissue(unittest.TestCase):
    def test_sync_and_real_held_event(self):
        before, _, _ = run(None)
        spans, moved, counts = run(r.PAID)
        self.assertEqual((before["next.pi"].end, spans["next.pi"].end), (80906, 54122))
        self.assertEqual(spans["slab.rsp.before"].end, 17820)
        self.assertEqual((spans["next.pi.launch.1"].end, spans["next.pi"].start), (17931,17931))
        self.assertEqual(spans["slab.rsp"].start, 17931)
        self.assertEqual(spans["slab.rsp"].end, 44700)
        self.assertEqual(before["sample"].end - spans["sample"].end, 26784)
        self.assertEqual((len(moved),counts["polls"],counts["moves"]), (1,1,1))

    def test_no_prediction_or_late_service(self):
        # Exactly one Count late for the first poll. Observe on the next sample.
        _, moved, counts = run(r.PAID, wire=17676)
        self.assertEqual((counts["polls"], moved["slab.rsp"]["poll"]), (2,18012))
        for n in (26880, 53000):
            spans, moved, counts = run(r.PAID, wire=n)
            self.assertFalse(moved)
            self.assertEqual(spans["next.pi.launch.1"].start, max(44636, n+81))

    def test_split_later_join(self):
        _, moved, counts = run(r.PAID, wire=23417)
        self.assertEqual(counts["polls"],24)
        self.assertEqual(moved["slab.rsp"]["poll"],23644)
        self.assertFalse(run(r.ARMS["single"],wire=23417)[1])

    def test_sparse_status_cadence(self):
        _, moved, counts = run(r.ARMS["sparse"], wire=23417)
        self.assertEqual((counts["polls"], moved["slab.rsp"]["poll"]), (4,23900))
        spans, moved, counts = run(r.ARMS["sparse"], wire=25900)
        self.assertEqual((counts["polls"], len(moved), spans["sample"].end), (5,0,80975))

    def test_vector_issue_floor(self):
        source = Path(__file__).resolve().parents[2]/"benchmarks/n64/kernels/rsp_scaled_i4.S"
        isa = source.read_text()
        macro = isa.split(".macro unpack_preloaded",1)[1].split(".endm",1)[0]
        body = isa.split(".Lbatch_inner_block:",1)[1].split("bnez t6, .Lbatch_inner_block",1)[0]
        unpack = sum(line.strip().startswith(("vand ","vmudl ")) for line in macro.splitlines())
        # Exclude the later VMADH used for scaling the corrected product.
        dot = sum(line.strip().startswith(("vmudh ","vmadh ")) for line in
                  body.rsplit("vsar $v31, COP2_ACC_HI",1)[0].splitlines())
        self.assertIn("li t6, 4", isa.split("ScaledGemv_Batch:",1)[1])
        self.assertEqual((unpack, body.count("unpack_preloaded"), dot), (24,4,64))
        self.assertEqual((4*unpack+dot)*4*3//4,480)

    def test_host_and_ownership_fences(self):
        for barrier in ("head","reader","service"):
            spans, moved, _ = run(r.PAID, barrier=barrier)
            self.assertFalse(moved)
            self.assertGreaterEqual(spans["next.pi.launch.1"].start, spans["slab.rsp"].end)

    def test_uncalibrated_commands_excluded(self):
        for name in ("ngram.project.weight", "vocab", "tile.host"):
            self.assertFalse(run(r.PAID, name=name)[1])
        self.assertEqual(r.geometry(dict(size=53664, weight="l22.down.weight")), (26,2))
        with self.assertRaises(ValueError):
            r.geometry(dict(size=53663, weight="l22.down.weight"))

    def test_join_contention_reaches_both_services(self):
        normal = run(r.PAID)[0]
        slow, moves, counts = run(r.ARMS["joint50"])
        delay = (moves["slab.rsp"]["joint"] + 1)//2
        self.assertEqual(counts["slow"], delay)
        for key in ("next.pi","slab.rsp","sample"):
            self.assertEqual(slow[key].end-normal[key].end, delay)
        self.assertEqual(slow["consume"].start, max(slow[k].end for k in ("next.pi","slab.rsp")))

    def test_stall_even_if_poll_misses(self):
        spans, moved, counts = run(r.ARMS["poll64"],wire=29000)
        self.assertFalse(moved)
        self.assertGreater(counts["polls"],0)
        self.assertEqual(spans["slab.rsp"].end,44636+64*counts["polls"])

    def test_status_and_clear_are_paid_inside_the_window(self):
        spans, moved, counts = run(r.ARMS["clear256"])
        offer = moved["slab.rsp"]
        self.assertEqual(offer["wire"] - offer["poll"], 64+256+79)
        self.assertEqual(counts["status"],64)
        self.assertEqual(counts["issue"],79)
        self.assertLessEqual(offer["wire"],offer["window"][1])
        self.assertEqual(spans["next.pi"].start, offer["wire"])


# sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.192
