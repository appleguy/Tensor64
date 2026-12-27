import io
import unittest
from itertools import combinations, product

from ..planner import route_cache as cache
from . import tinybrain_v6 as v
from .image_c_sd import ExpertReplay
from .q8_head_padded import STAGES, resident_costs, streamed_head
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

    def test_image_c_observed_transport_owns_cold_pi_and_keeps_staging(self):
        bits = (8, 8, 8)
        head = (100,) * 7 + (4_000_000,) * 146
        full = v.experts(bits, 1, "image_c", 65, 2, cold_transport=ExpertReplay(head, True))
        band = v.experts(bits, 1, "image_c", 65, 2, cold_transport=ExpertReplay(head, False))
        self.assertLess(band.makespan_ticks, full.makespan_ticks)
        for schedule in (full, band):
            spans = schedule.spans
            self.assertFalse(any(s.name.endswith(".sd") for s in spans))
            self.assertEqual(schedule.resource_busy_ticks["sd"], 0)
            self.assertEqual(sum(s.end - s.start for s in spans
                                 if "pi" in s.resources and s.name.startswith("bundle2.")),
                             1_143_625)
            self.assertEqual(sum("pi" in s.resources and s.name.startswith("bundle2.")
                                 for s in spans), 37)
            first = schedule.span("bundle2.gate.0.pi")
            self.assertGreaterEqual(first.start, schedule.span("bundle1.down.704.pi").end)
            self.assertGreaterEqual(first.start, schedule.span("bundle1.down.640.dot").end)
            split = schedule.span("bundle2.gate.128.pi.part0")
            self.assertGreaterEqual(split.start, schedule.span("bundle2.gate.0.dot").end)
            self.assertGreaterEqual(schedule.span("bundle2.gate.128.dot").start,
                                    schedule.span("bundle2.gate.128.pi").end)
            self.assertEqual(schedule.span("bundle3.case_origin").end,
                             schedule.span("bundle2.down.704.pi").end)
        self.assertEqual(full.resource_busy_ticks["pi"], band.resource_busy_ticks["pi"])
        self.assertEqual(full.span("bundle2.gate.0.head").end, 4_000_000)
        self.assertEqual(band.span("bundle2.gate.0.head").end, 100)
        with self.assertRaises(ValueError):
            v.experts(bits, 2, "image_c", 65, 1, cold_transport=ExpertReplay(head, False))

    def test_image_c_both_fences_on_each_source_history(self):
        def prompt(name, group):
            route = ",".join([group] * 12)
            return (f"STEP\t{name}\t8\tfree\t0\t25\t30\t{route}\n"
                    f"STEP\t{name}\t8\tfree\t1\t30\t7\t{route}\n")

        trace = prompt("x", "0,1,2,3") + prompt("y", "4,5,6,7")
        control = read_trace(io.StringIO(trace))[0][8, "free"]
        receipt = dict(background_bytes=0, issue_count=10, observe_count=10,
                       total_count=6_000_000, band_ready_ticks=list(range(5_000_001, 5_000_029)))
        cases = v.compare_image_c_history(control, [
            dict(receipt, case="full0", observed_ticks=[100] * 7 + [4_000_000] * 146),
            dict(receipt, case="band1", observed_ticks=[4_000_000] * 153),
        ])["cases"]
        self.assertGreater(cases[0]["locality"]["static"]["mean_saved_ms"], 0)
        self.assertEqual(cases[1]["locality"]["static"]["mean_saved_ms"], 0)
        self.assertEqual(cases[0]["locality"]["lru"]["tokens"], 2)

    def test_image_c_extent_fences_use_exact_descriptor_ends(self):
        route = ",".join(["0,1,2,3"] * 12)
        trace = "".join(f"STEP\t{name}\t8\tfree\t{i}\t30\t30\t{route}\n"
                        for name in ("x", "y") for i in range(2))
        control = read_trace(io.StringIO(trace))[0][8, "free"]
        sectors = [204] * 12
        observed = [100, 700] + [4_000_000] * 10
        ends = tuple((i + 1) * 204 * 512 for i in range(12))
        replay = ExpertReplay(observed, False, ends)
        self.assertEqual([replay.band(i)[0] for i in range(4)], [100, 100, 700, 700])
        receipt = dict(geometry="uniform", case="band1", background_bytes=0,
                       observed_ticks=observed, issue_count=10, observe_count=10,
                       total_count=6_000_000, first_pi=100,
                       band_ready_ticks=list(range(5_000_001, 5_000_029)))
        verified = dict(mode="image_c", timing_usable=True, cases=[receipt],
                        summary={"uniform": {"sectors": sectors}})
        result = v.compare_image_c_history(control, {"result": verified})["cases"][0]
        self.assertEqual(result["first_band_head_ticks"], 100)
        self.assertEqual(result["bundle_head_ticks"], 4_000_000)
        self.assertEqual(result["descriptor_end_bytes"], ends)
        self.assertGreater(result["locality"]["static"]["mean_saved_ms"], 0)
        with self.assertRaises(ValueError):
            ExpertReplay(observed, False, (*ends[:-1], ends[-1] - 512))

    def test_cold_consumer_serializes_pi_and_prefetch_preserves_work(self):
        sd = v.image_c_sd
        head = (100,) * 153
        cost = (10_000,) * len(sd.EXPERT_BANDS)
        serial = sd.ConsumedExpertReplay(head, False, consumer_ticks=cost)
        prefetch = sd.ConsumedExpertReplay(head, False, consumer_ticks=cost, prefetch=True)
        expected = 100 + sum(cost) + sum(sum(serial.band(i)[1]) for i in range(len(cost)))
        self.assertEqual(serial.transport_wall()["wall"], expected)
        self.assertLess(prefetch.transport_wall()["wall"], expected)
        run = v.experts((8, 8, 8), 1, "image_c", 65, 4, cold_transport=serial)
        self.assertEqual(run.span("bundle0.gate.0.dot").end - run.span("bundle0.gate.0.dot").start,
                         cost[0])
        self.assertGreaterEqual(run.span("bundle0.gate.64.pi").start,
                                run.span("bundle0.gate.0.dot").end)

    def test_dense_head_period_keeps_first_fill_and_final_drain_once(self):
        modes = ("larger_first", "checkpoint", "checkpoint", "larger_first")
        capture = dict(mode="image_c", timing_usable=True, board={"bytes": 104448},
                       vector_prep={"total": 12}, splits=[], cases=[
                           dict(mode=mode, bands=[{"compute_lo": 10 + i * 20} for i in range(64)],
                                total=10 + 63 * 20 + 30) for mode in modes])
        projected = v.dense_head_period(capture)
        self.assertEqual(projected["projected_wall_count"]["checkpoint"],
                         [10 + 249 * 20 + 30] * 2)
        self.assertEqual(projected["prep_count"], 12)

    def test_dense_cart_capacity_protects_saves_and_usb_window(self):
        for bounded, slots in ((False, 8), (True, 13)):
            layout = v.dense_cart_placement(bounded_usb=bounded)
            self.assertEqual(layout["hot_slots"], slots)
            self.assertEqual(layout["head"][0] % (128 * 1024), 0)
            self.assertEqual(layout["cold_scratch"][0] % (128 * 1024), 0)
            for offset in layout["hot_offsets"]:
                end = offset + v.image_c_sd.EXPERT_BYTES
                self.assertGreaterEqual(offset, layout["cold_scratch"][1])
                self.assertTrue(end <= layout["usb"][0] or offset >= layout["usb"][1])
                self.assertLessEqual(end, layout["save"][0])

    def test_padded_head_prices_complete_resident_band_and_one_vector_prep(self):
        sample = dict(zip(STAGES, (650, 28000, 48000, 14500, 66000, 850), strict=True))
        band = sum(sample.values())
        capture = {
            "vector_prep": {"quant": 50544, "writeback": 669, "total": 51213},
            "padded_passes": [
                dict(sample, arm=arm, band_total=band)
                for arm in ("ref_fp16", "live_fp16", "live_pos_fp16", "live_fp32")
                for _ in range(6)
            ],
        }
        measured = resident_costs(capture)
        self.assertEqual(measured["arms"]["live_pos_fp16"]["mean_count"]["winner"], 850)
        compact = streamed_head("live_pos_fp16", band, 51213, 49.33)
        wide = streamed_head("live_fp32", band, 51213, 49.33)
        self.assertEqual(compact["band_pi_requests"], 3)
        self.assertEqual(wide["band_pi_bytes"] - compact["band_pi_bytes"], 6144)
        self.assertEqual(compact["embedding_group_bytes"], 6528)
        self.assertEqual(wide["embedding_group_bytes"], 6912)
        pi = compact["band_pi_count"]
        self.assertEqual(compact["serial_head_count"], 51213 + 250 * (pi + band))
        self.assertEqual(compact["ideal_overlap_head_count"], 51213 + pi + 250 * band)
        with_merge = streamed_head("live_pos_fp16", band, 51213, 49.33, global_merge_count=200)
        self.assertEqual(with_merge["serial_head_count"] - compact["serial_head_count"], 200)
        self.assertEqual(with_merge["ideal_overlap_head_count"] - compact["ideal_overlap_head_count"], 200)
        capture["padded_passes"][-1]["band_total"] += 1
        with self.assertRaises(ValueError):
            resident_costs(capture)

    def test_same_linked_break_groups_both_modes_without_reusing_control_service(self):
        prep = dict(quant=50306, writeback=696, total=51002)
        base = dict(zip(STAGES, (631, 23076, 25689, 9837, 67320, 789), strict=True))
        rows = []
        for arm in ("live_pos_fp16", "live_fp32"):
            for flag in (0, 1):
                counts = dict(base, run_wait=base["run_wait"] + flag * 15000)
                rows.extend(dict(counts, arm=arm, intr_break=flag, band_total=sum(counts.values()))
                            for _ in range(6))
        capture = dict(vector_prep=prep, padded_passes=rows, break_control=True)
        with self.assertRaises(ValueError):
            resident_costs(capture)
        measured = resident_costs(capture, break_control=True)
        self.assertEqual(len(measured["arms"]), 4)
        self.assertEqual(measured["vector_prep"], prep)
        control = measured["arms"]["live_pos_fp16_intr1"]
        polling = measured["arms"]["live_pos_fp16_intr0"]
        self.assertEqual(polling["break_mode"], "polling_only")
        self.assertEqual(control["layout"], "live_pos_fp16")
        self.assertEqual(control["mean_count"]["band_total"]-polling["mean_count"]["band_total"],
                         15000)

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
