import unittest

from .image_c_sd import (
    BENCH_BACKGROUND_BYTES, BENCH_SCRATCH_OFFSET, Costs, EXPERT_BYTES,
    GATE_BAND_BYTES, IMAGE_C_PI_MB_S, JOB_BYTES, PI_CHUNK_BYTES, PI_PAGE_BYTES, RING_SLOTS,
    ConsumedExpertReplay, compare, matched_pi_controls, one_chunk_lookahead,
    probe_rate_control, replay_benchmark_case,
    replay_observed, ticks,
)
from .image_c_sd_feedback import (
    PIHostOccupancy, checksum_predictions, completion, descriptor_controls, fit_no_background, simulate,
)


class ImageCSD(unittest.TestCase):
    def test_one_chunk_lookahead_checks_release_before_compute(self):
        head = (10,) * 7 + (100_000,) * 146
        replay = ConsumedExpertReplay(head, False, consumer_ticks=(70_000,) * 28)
        serial = one_chunk_lookahead(replay, enabled=False)
        prefetch = one_chunk_lookahead(replay, enabled=True)
        self.assertEqual(serial["wall"], replay.transport_wall()["wall"])
        self.assertFalse(prefetch["rows"][0]["next_prefetched"])
        self.assertTrue(prefetch["rows"][1]["next_prefetched"])
        prefix, suffix = replay.band(2)[1]
        self.assertEqual(prefetch["rows"][1]["hidden_pi"], prefix)
        self.assertEqual(prefetch["rows"][2]["ready"] - prefetch["rows"][1]["joined"], suffix)
        self.assertFalse(prefetch["rows"][-1]["next_prefetched"])

    def test_descriptor_controls_keep_pi_cuts_and_use_observed_prefix(self):
        source = dict(case="full0", background_bytes=0, head_batches=153, first_published=12402,
                      first_head=50917, final_head=4336462, issue=55376, observe=258710,
                      polls=1679, other=4028138)
        result = descriptor_controls({"samples": [source]}, fixed_counts=(0,))
        expected = {"short16": (7, 153), "natural_band": (1, 28), "uniform204": (1, 12)}
        for name, (first_job, jobs) in expected.items():
            layout = result["layouts"][name]
            self.assertEqual(layout["band_jobs"][0], first_job)
            arm = result["fits"][1]["arms"][name]["per_band"]
            full = result["fits"][1]["arms"][name]["full_bundle"]
            self.assertEqual(len(arm["observed_ticks"]), jobs)
            self.assertEqual(arm["bursts"], full["bursts"])
            self.assertEqual(arm["bursts"], 37)
            self.assertGreaterEqual(arm["first_pi_start"], arm["observed_ticks"][first_job-1])
            self.assertGreaterEqual(full["first_pi_start"], full["final_head"])
            self.assertEqual(arm["band_ready_ticks"][-1], arm["total"])

    def test_paired_checksum_join_uses_shared_pi_budget_and_waits_to_poll(self):
        cost = fit_no_background(dict(
            case="full0", background_bytes=0, head_batches=153, first_published=12402,
            first_head=50917, final_head=4336462, issue=55376, observe=258710,
            polls=1679, other=4028138,
        ))
        burst = 32 * 1024
        common = dict(full_bundle=False, background_burst=burst, consumer_ticks=(80_000,) * 28)
        serial = simulate(cost, **common, join_mode="serial")
        overlap = simulate(cost, **common, join_mode="overlap")
        self.assertEqual(serial["first_ready"], overlap["first_ready"])
        for mode, run in (("serial", serial), ("overlap", overlap)):
            self.assertEqual(len(run["background_pi"]), BENCH_BACKGROUND_BYTES // burst)
            self.assertEqual(len(run["joined_background"]), 28)
            for (pi_start, pi_end), (cpu_start, cpu_end) in zip(
                run["joined_background"], run["consumer_spans"]
            ):
                self.assertEqual(cpu_start, pi_end if mode == "serial" else pi_start)
                self.assertFalse(any(pi_start < t < max(pi_end, cpu_end)
                                     for t in run["observed_ticks"]))
            tail = completion(run)
            self.assertEqual(tail["tail_background_pi_count"] + tail["tail_other_count"]
                             + tail["expert_or_consumer_end"], run["total"])
        self.assertLess(overlap["total"], serial["total"])
        self.assertEqual(overlap["total"], simulate(cost, **common, join_mode="overlap",
                                                   overlap_pi_count=10_000)["total"])
        stretched = simulate(cost, **common, join_mode="overlap", overlap_pi_count=100_000)
        self.assertGreater(stretched["total"], overlap["total"])
        self.assertGreater(stretched["last_join_end"], stretched["consumer_spans"][-1][1])
        self.assertGreaterEqual(completion(stretched)["expert_or_consumer_end"],
                                stretched["last_join_end"])
        occupancy = PIHostOccupancy(setup=41, acknowledge=20, turn_gap=396)
        split = simulate(cost, **common, join_mode="overlap", host_occupancy=occupancy)
        pi_start, pi_end = split["joined_background"][0]
        cpu_start, cpu_end = split["consumer_spans"][0]
        self.assertEqual(pi_end - pi_start, occupancy.setup + ticks(burst / IMAGE_C_PI_MB_S))
        self.assertEqual(cpu_start - pi_start, occupancy.setup)
        self.assertGreaterEqual(split["expert_pi"][1][-2],
                                max(pi_end, cpu_end) + occupancy.acknowledge)

    def test_lighter_background_sweep_partitions_tail_without_repricing_pi(self):
        source = dict(case="full0", background_bytes=0, head_batches=153, first_published=12402,
                      first_head=50917, final_head=4336462, issue=55376, observe=258710,
                      polls=1679, other=4028138)
        fit = checksum_predictions({"samples": [source]}, (95000, 63500),
                                   background_sweep=True)["fits"][1]
        arms = {arm["background_bytes"]: arm for arm in fit["arms"] if not arm["full_bundle"]}
        light, heavy = arms[1 << 20], arms[3 << 19]
        self.assertEqual(light["checksum"]["first_ready"], heavy["checksum"]["first_ready"])
        self.assertEqual(light["checksum_completion"]["tail_background_requests"], 0)
        self.assertGreater(heavy["checksum_completion"]["tail_background_requests"], 0)
        for arm in arms.values():
            tail = arm["checksum_completion"]
            self.assertEqual(sum(tail[key] for key in ("expert_or_consumer_end",
                                                      "tail_background_pi_count", "tail_other_count")),
                             arm["checksum"]["total"])
        run = simulate(fit_no_background(source), full_bundle=False, background_burst=32*1024,
                       background_bytes=0, consumer_ticks=(1,) + (0,)*27)
        self.assertEqual(completion(run)["expert_or_consumer_end"], run["last_ready"])

    def test_checksum_calibration_keeps_first_ready_and_prices_empty_polls(self):
        source = dict(case="full0", background_bytes=0, head_batches=153, first_published=12402,
                      first_head=50917, final_head=4336462, issue=55376, observe=258710,
                      polls=1679, other=4028138)
        counts = list(range(2000, 2028))
        prediction = checksum_predictions({"samples": [source]}, counts)
        self.assertEqual(prediction["total_consumer_count"], sum(counts))
        fit = prediction["fits"][1]
        arm = next(a for a in fit["arms"] if a["background_kib"] == 16 and not a["full_bundle"])
        self.assertEqual(arm["delta"]["first_ready"], 0)
        self.assertEqual(arm["delta"]["background_before_first_pi"], 0)
        self.assertEqual([end-start for start, end in arm["checksum_consumer_spans"]], counts)
        for key in ("control", "checksum"):
            service = arm[key]
            self.assertGreater(service["empty_polls"], 0)
            self.assertEqual(service["observe_count"], service["polls"] * fit["costs"]["poll"])
        self.assertLess(arm["delta"]["empty_polls"], 0)

    def test_moving_observation_changes_when_the_next_background_burst_can_issue(self):
        control = dict(case="full0", background_bytes=0, head_batches=153, first_published=12402,
                       first_head=50917, final_head=4336462, issue=55376, observe=258710,
                       polls=1679, other=4028138)
        fitted = fit_no_background(control)
        for kib, before_first in ((16, 14), (32, 7), (64, 4)):
            result = simulate(fitted, full_bundle=False, background_burst=kib * 1024)
            self.assertEqual(result["background_before_first_pi"], before_first)
            self.assertEqual(len(result["expert_pi"]), 37)
            observed = result["observed_ticks"]
            self.assertGreaterEqual(result["first_pi_start"], observed[6])
            self.assertTrue(any(a == b for a, b in zip(observed, observed[1:])))
            for first, count, start, _ in result["publish_spans"]:
                self.assertLessEqual(first + count - sum(t <= start for t in observed), RING_SLOTS)
        with self.assertRaises(ValueError):
            fit_no_background(dict(control, background_bytes=BENCH_BACKGROUND_BYTES))

    def test_cpu_consumer_holds_host_but_card_can_advance(self):
        fitted = fit_no_background(dict(
            case="full0", background_bytes=0, head_batches=153, first_published=12402,
            first_head=50917, final_head=4336462, issue=55376, observe=258710,
            polls=1679, other=4028138,
        ))
        run = simulate(fitted, full_bundle=False, background_burst=32 * 1024,
                       consumer_count_per_equivalent=66323)
        cpu = run["consumer_spans"]
        self.assertEqual(len(cpu), 28)
        self.assertEqual(cpu[0][1] - cpu[0][0], 33162)
        self.assertEqual(cpu[-1][1] - cpu[-1][0], 22108)
        self.assertTrue(all(end <= start for (_, end), (start, _) in zip(cpu, cpu[1:])))
        self.assertEqual(run["total"], cpu[-1][1])
        observed = run["observed_ticks"]
        for start, end in cpu:
            self.assertFalse(any(start < t < end for t in observed))
        self.assertTrue(any(a == b for a, b in zip(observed, observed[1:])))

    def test_ring_credits_require_observation_and_pi_is_nonpreemptive(self):
        result = compare(Costs(40, 2, 3, 7, 200), background_bytes=PI_CHUNK_BYTES + 8)
        for mode in ("full_bundle", "per_band"):
            arm = result[mode]
            count = 0
            for start, _, issued in arm["issue_spans"]:
                count += issued
                self.assertLessEqual(count - sum(t <= start for t in arm["observed_at"]), RING_SLOTS)
            self.assertEqual(count, 153)
            self.assertEqual(arm["issue_spans"][0][2], 63)
            self.assertEqual(sum(x[2] for x in arm["expert_pi"]), EXPERT_BYTES)
            self.assertEqual([x[2] for x in arm["background_pi"]], [PI_CHUNK_BYTES, 8])
            self.assertTrue(all(m <= o for m, o in zip(arm["media_done"], arm["observed_at"])))
            for start, end, _ in arm["poll_spans"]:
                for ps, pe, _ in arm["expert_pi"] + arm["background_pi"]:
                    self.assertTrue(end <= ps or pe <= start)
        self.assertLess(result["per_band"]["consumer_data_ready"][0],
                        result["full_bundle"]["consumer_data_ready"][0])

    def test_observed_batch_and_cross_descriptor_cuts(self):
        observed = [100] * 6 + [500] * 56 + [10000] * 91
        result = replay_observed(observed, bands=(GATE_BAND_BYTES, EXPERT_BYTES - GATE_BAND_BYTES))
        self.assertEqual(result["band_sd_observed"], [500, 10000])
        self.assertEqual(result["bundle_observed"], 10000)
        self.assertEqual(result["full_bundle"]["consumer_data_ready"][0]
                         - result["per_band"]["consumer_data_ready"][0], 9500)
        with self.assertRaises(ValueError):
            replay_observed(observed[::-1])

    def test_observed_probe_terminal_has_no_second_poll_charge(self):
        result = probe_rate_control()
        self.assertEqual(result["band_sd_observed"][0], ticks(7 * 12625 / 16))
        self.assertEqual(result["bundle_observed"], ticks(153 * 12625 / 16))
        self.assertFalse(result["consumer_priced"])

    def test_consumer_backpressure_releases_two_buffers(self):
        band = JOB_BYTES
        bands = (band, band, band, EXPERT_BYTES - 3 * band)
        work = (100000, 100000, 100000, 100000)
        result = replay_observed([0] * 153, bands=bands, consumer_ticks=work)["per_band"]
        self.assertGreater(result["consumer_data_ready"][2], result["consumer_end_known_work"][0])
        self.assertEqual(result["known_wall"], result["consumer_end_known_work"][-1])

    def test_matched_controls_freeze_page_cuts_and_burst_priority(self):
        full, band, full_bg, band_bg = matched_pi_controls()["arms"]
        for arm in (full, band, full_bg, band_bg):
            spans = arm["expert_pi"]
            self.assertEqual(len(spans), 37)
            self.assertEqual(sum(span[3] for span in spans), EXPERT_BYTES)
            for index, _, offset, size, start, _ in spans:
                self.assertEqual(offset // PI_PAGE_BYTES, (offset + size - 1) // PI_PAGE_BYTES)
                self.assertLessEqual(size, PI_CHUNK_BYTES)
                self.assertGreaterEqual(start, arm["band_head_ticks"][index])
            self.assertEqual([x[2:4] for x in spans if x[0] == 2], [
                (BENCH_SCRATCH_OFFSET + 104448, 26624),
                (BENCH_SCRATCH_OFFSET + 131072, 25600),
            ])
        self.assertEqual(len(full_bg["background_pi"]), 32)
        self.assertEqual(full_bg["known_wall_ticks"], full["known_wall_ticks"])
        self.assertEqual(band["band_ready_ticks"][0], 306522)
        self.assertEqual(band_bg["band_ready_ticks"][0], 346245)
        first_head = band_bg["band_head_ticks"][0]
        first_start = band_bg["expert_pi"][0][-2]
        self.assertIn(first_start, [burst[-1] for burst in band_bg["background_pi"]
                                    if burst[-2] < first_head < burst[-1]])
        self.assertNotIn(first_start, [burst[-2] for burst in band_bg["background_pi"]])

    def test_benchmark_receipt_keeps_aggregate_costs_out_of_frozen_release(self):
        case = {
            "case": "band2", "background_bytes": BENCH_BACKGROUND_BYTES,
            "observed_ticks": [100] * 7 + [200] * 56 + [500] * 90,
            "issue_count": 91, "observe_count": 30, "total_count": 100000,
            "band_ready_ticks": list(range(1000, 29000, 1000)),
        }
        result = replay_benchmark_case(case)
        replay = result["conditional_pi_replay"]
        self.assertEqual(replay["band_head_ticks"][0], 100)
        self.assertEqual(replay["band_head_ticks"][-1], 500)
        self.assertEqual(result["band_ready_residual_ticks"][0], 1000 - replay["band_ready_ticks"][0])
        self.assertEqual(result["recorded_issue_count"], 91)
        self.assertEqual(result["recorded_observe_count"], 30)
        same_replay = replay_benchmark_case({**case, "issue_count": 0, "observe_count": 0})
        self.assertEqual(replay, same_replay["conditional_pi_replay"])
        with self.assertRaises(ValueError):
            replay_benchmark_case({**case, "case": "full3",
                                   "band_ready_ticks": list(range(1, 29))})
