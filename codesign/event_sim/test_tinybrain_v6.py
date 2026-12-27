import io
import unittest
from itertools import combinations, product

from ..planner import route_cache as cache
from . import tinybrain_v6 as v
from .v6_trace import read_trace, direct, compare


class Locality(unittest.TestCase):
    def test_same_layer_hits_precede_insertions(self):
        rows = [((1, 2),), ((3, 2),), ((2, 1),)]
        self.assertEqual(list(cache.global_lru(rows, 1)), [(2,), (1,), (2,)])
        plan = cache.fit([rows], 1, 2)
        self.assertEqual(plan[1], (((2,), 0),))
        self.assertEqual(list(cache.replay([((3, 1),)], plan[1])), [(2,)])

    def test_clairvoyant_bound_vs_all_replacements(self):
        def options(ids, capacity):
            return [frozenset(part) for n in range(capacity+1)
                    for part in combinations(ids, n)]
        for groups in product(list(combinations(range(3), 2)), repeat=3):
            rows = [(g,) for g in groups]
            for slots in range(4):
                states = dict.fromkeys(options(range(3), slots), 0)
                for group in groups:
                    new = {}
                    for resident, cost in states.items():
                        value = cost + len(set(group)-resident)
                        for nxt in options(resident.union(group), slots):
                            new[nxt] = min(new.get(nxt, 99), value)
                    states = new
                self.assertEqual(cache.optimal_misses(rows, slots), min(states.values()))

    def test_layer_ids_do_not_alias(self):
        rows = [((0,), (0,))]*3
        self.assertEqual(cache.optimal_misses(rows, 1), 3)
        self.assertEqual(sum(map(sum, cache.global_lru(rows, 1))), 6)
        self.assertEqual(cache.optimal_misses(rows, 2), 0)

    def test_leave_one_prompt_out(self):
        sequences = {"abc": [((0, 1, 2, 3),)*12]*3,
                     "xyz": [((4, 5, 6, 7),)*12]*3}
        for _, _, cases, _ in v.policies(sequences, [8], True):
            self.assertEqual(sum(map(sum, cases["static"])), 144)
            self.assertEqual(sum(map(sum, cases["partition"])), 144)


class Tick(unittest.TestCase):
    def test_memory(self):
        q8 = v.footprint((8, 8, 8), 1)
        self.assertEqual((q8["slots"], q8["bundle"]), (14, 1253376))
        self.assertEqual(q8["pi_bytes"], 100073472*34//32 + 816)
        self.assertEqual(v.footprint((6, 6, 8), 1)["bundle"], 1056768)
        self.assertLessEqual(q8["rdram_bytes"], 8*v.MIB)
        self.assertLessEqual(q8["cart_bytes"], 64*v.MIB)
        with self.assertRaises(ValueError):
            v.footprint((8, 8, 8), 16)

    def test_fences(self):
        for link in v.LINKS:
            for stages in (1, 2, 4):
                s = v.experts((6, 6, 8), stages, link, 65, 4)
                for i in range(4):
                    fill = s.span(f"bundle{i}.sd")
                    self.assertLessEqual(fill.end, s.span(f"bundle{i}.gate.0.pi").start)
                    if i >= stages:
                        self.assertGreaterEqual(fill.start,
                            s.span(f"bundle{i-stages}.down.704.pi").end)
                if link != "image_c":
                    self.assertGreaterEqual(s.makespan_ticks,
                        s.resource_busy_ticks["sd"] + s.resource_busy_ticks["pi"])
                self.assertGreaterEqual(s.span("bundle0.gate.128.pi").start,
                                        s.span("bundle0.gate.0.dot").end)

    def test_no_cold_bytes(self):
        bits = (8, 8, 8)
        self.assertFalse(any(t.name.endswith(".sd")
                             for t in v.experts(bits, 1, "stock", 65, 0).spans))
        warm = v.elapsed([0]*12, bits, 1, "tuned", 128)
        self.assertGreater(warm, v.footprint(bits, 1)["pi_bytes"]/49330)
        self.assertGreater(v.elapsed([4]*12, bits, 1, "tuned", 128), warm)

    def test_trace(self):
        ids = ",".join(["0,1,2,3"]*12)
        first = f"STEP\tx\t8\tfree\t0\t25\t7\t{ids}"
        trace = first + f",{ids}\t500\t1\t512\t1\t1" + ",0"*15
        control = read_trace(io.StringIO(trace))[0][8, "free"]
        step = control["x"][0]
        self.assertEqual(step.n_input, 2)
        self.assertEqual(direct(step, 128)["bytes"], 512)
        probe = "\n".join([first, first.replace("\t8\t", "\t6\t"),
                           first.replace("8\tfree", "6\tmatched")])
        self.assertEqual(compare(control, read_trace(io.StringIO(probe))[0], 6)["exact"], ["x"])
        for bad in (trace.replace("512", "511"), trace.replace("0,1", "1,1")):
            with self.assertRaises(ValueError):
                read_trace(io.StringIO(bad))
