"""Schedule-level checks including rank visibility and staging lifetimes."""
from importlib.util import find_spec
import unittest

from .projection_tick import CAPACITIES, Stage, lower
from .resource_dag import schedule_tasks
from .scaled_graph import footprint, graph
from .scaled_tick import compare, program, routing_fences


@unittest.skipUnless(find_spec("onnx"), "install ONNX")
class ScaledScheduleTest(unittest.TestCase):
    def test_expert_weight_reads_require_rank_including_down(self):
        g = graph("S2", 384)
        fences = routing_fences(g)
        self.assertEqual(len(fences), 8 * 2 * 3)
        tasks, info = program(g, footprint("S2", 384))
        self.assertEqual(info["unpriced_operator_cuts"], {})
        self.assertEqual(sum(t.name.endswith(".mixer") for t in tasks), 4)
        spans = {s.name: s for s in schedule_tasks(tasks, CAPACITIES).spans}
        for node, identity in fences.items():
            self.assertEqual(g.nodes[node]["name"].rsplit(".", 1)[0],
                             g.nodes[identity]["name"].removesuffix(".input"))
            reads = [s for s in spans.values() if s.name.startswith(node + ".") and s.name.endswith(".pi")]
            self.assertTrue(reads)
            for read in reads:
                self.assertIn(identity + ".cut", read.dependencies)
                self.assertGreaterEqual(read.start, spans[identity + ".cut"].end)
        self.assertFalse(any(".shared." in g.nodes[n]["name"] for n in fences))

    def test_contiguous_staging_never_clobbers_a_live_reader(self):
        g = graph("S1", 128)
        transfers = {}
        capacity = 256 << 10
        tasks, info = program(g, footprint("S1", 128), staging_bytes=capacity, transfers=transfers)
        spans = {s.name: s for s in schedule_tasks(tasks, CAPACITIES).spans}
        live, count = [], 0
        for name, slab in transfers.items():
            start = spans[name].start
            left = slab["staging_offset"]
            right = left + slab["size"]
            self.assertLessEqual(right, capacity)
            self.assertEqual(left % 8, 0)
            live = [(l, r, t) for l, r, t in live if t > start]
            self.assertTrue(all(right <= l or left >= r for l, r, _ in live))
            live.append((left, right, spans[slab["reader"]].end))
            count += slab["size"]
        self.assertEqual(count + info["lookup_pi_bytes"], info["pi_bytes"])
        self.assertEqual(count, info["unique_projection_bytes"])

    def test_attention_prices_follow_span_and_cpu_join(self):
        g = graph("S1", 384)
        tasks, _ = program(g, footprint("S1", 384), pinned=True)
        spans = {s.name: s for s in schedule_tasks(tasks, CAPACITIES).spans}
        groups = {}
        for node, data in g.nodes(data=True):
            if data["op"] == "GroupedCausalAttention":
                qk, softmax, av = [spans[node + "." + op] for op in ("qk", "softmax", "av")]
                self.assertLessEqual(qk.end, softmax.start)
                self.assertLessEqual(softmax.end, av.start)
                groups[data["attrs"]["span"]] = qk.end - qk.start
        self.assertAlmostEqual(groups[384] / groups[96], 4, places=4)
        self.assertFalse(any(t.name.endswith(".embedding_read") for t in tasks))

    def test_budget_and_placement_search(self):
        for arch in ("S1", "S2"):
            report = compare(arch, 384)
            row = report["selected"]
            self.assertEqual(report["evidence"], "SIM-UNVALIDATED")
            self.assertLessEqual(row["ms"], min(x["ms"] for x in report["placements"]))
            self.assertLess(row["ms"], report["placements"][0]["ms"])
            self.assertLessEqual(row["lower_bound_ms"], row["ms"])
            self.assertLessEqual(row["pi_rsp_overlap_ms"], min(row["service_ms"][r] for r in ("pi", "rsp")))
            self.assertLessEqual(row["rdram_bytes"], 8 << 20)
            self.assertGreater(report["sensitivity"]["rsp_80pct_rate_ms"], row["ms"])
            self.assertEqual(report["memory"]["projection_bytes"] + row["lookup_pi_bytes"],
                             row["pi_bytes"] + row["resident_projection_bytes"])

    def test_bad_bindings_and_unsupported_ops_fail(self):
        g = graph("S2", 128)
        node = next(iter(routing_fences(g)))
        with self.assertRaisesRegex(ValueError, "ancestor"):
            lower(g, fetch_after={node: node})
        with self.assertRaisesRegex(ValueError, "unused stages"):
            lower(g, stages={node: [Stage("dup", "cpu", 5)]})
        with self.assertRaisesRegex(ValueError, "staging_bytes"):
            lower(g, staging_bytes=1024)
        router = next(n for n in g if g.nodes[n]["op"] == "HeadGate")
        g.nodes[router]["op"] = "NovelGate"
        with self.assertRaisesRegex(ValueError, "unpriced calls.*NovelGate"):
            program(g, footprint("S2", 128))

    @unittest.skipUnless(find_spec("ortools"), "install OR-Tools")
    def test_solver_can_improve_a_feasible_warm_start(self):
        from .cpsat_pipeline import solve_pipeline
        from .resource_dag import Task
        tasks = [Task("first", 2, ("pi",)), Task("second", 5, ("pi",)),
                 Task("tail", 8, ("rsp",), ("second",))]
        plan = solve_pipeline(tasks, CAPACITIES, warm_start=True)
        self.assertTrue(plan.optimal)
        self.assertEqual(plan.makespan_ticks, 13)
        self.assertEqual(plan.replay.span("second").start, 0)
