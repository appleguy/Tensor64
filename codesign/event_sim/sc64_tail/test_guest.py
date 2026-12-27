"""Synthetic guest checks. The full RTL sweep uses guest.sh and analyze_guest.py."""
from itertools import accumulate, groupby
import unittest
from unittest.mock import patch

from . import analyze_guest as guest
from .analyze import verify_changes
from .profile_guest import profile
from .publication import calibrate, card_service, score, slow_contrasts
from .continuation import compare_chain, prices, residual_metrics
from .partition import COST_NS, prices as media_prices, recut
from .analyze import shape
from .phase_chain import average_dat, residuals
from .resident_chain import dense_costs, transform
from .resident_score import groups, compute_profile, paired
from .window_service import isolated_service
from .window_diagnostics import decision
from .window_compute import cross_profiles, profiles as transfer_profiles
from .late_gate import offsets, with_shift, responses


def serial():
    # A fast card makes one poll sufficient per publication. Events for
    # each descriptor retire together inside that poll in this test double.
    start = 0
    visible = []
    spans = []
    rows = ["GW_PLAN,0,5000,140,300,0"]
    sent = 0
    for i, parts in groupby(guest.chunks(), key=lambda p: p[0]):
        if i in (0, 14, 28):
            n, ack = {0: (11, 0), 14: (6, 14*52224), 28: (5, 1253376)}[i]
            rows.append(f"GW_PUB,{sent},{n},{i},{sent},{ack},{start},{start+100}")
            start += 100
            if i == 0:
                start += 5300
            visible.extend([start+50]*n)
            if i:
                index, offset, length = next(parts)
                rows.append(f"GW_PI,{index},{offset},{length},0,{start},{start+20}")
                start += 20
            rows.append(f"GW_POLL,{int(i != 0)},{start},{start+300},{sent},{sent+n},{sent+n}")
            start += 300
            sent += n
        for index, offset, length in parts:
            rows.append(f"GW_PI,{index},{offset},{length},0,{start},{start+20}")
            start += 20
        rows.append(f"GW_CONSUME,{i},{start},{start+50},{start+50},0,{sent}")
        gate = 100 if i % 28 == 15 else 0
        spans.append((i, 50, gate))
        start += 50+gate
    rows.append(f"GW_DONE,{start},3,74,0,1253376,0")
    arm = dict(pi_words=guest.WINDOW, minfill=2, trace_changes=88,
               internal=[dict(status=t, dat=t-4, dma=t-6) for t in visible],
               jobs=[dict(dat_ns=1, gap_ns=2, status_count=2) for t in visible])
    return dict(plan={}, arms=[arm], cycles=start+100), rows, spans


class GuestTest(unittest.TestCase):
    def test_fourth_gate_shift_does_not_change_calibration(self):
        def control(value):
            gates = [dict(after=i, count=10000) for i in (15, 43, 71)]
            return dict(cases=[dict(gate_spans=gates+[dict(after=99, count=value)])])
        source = {144: control(60000), 160: control(62840.5)}
        values = offsets(source)
        self.assertEqual(values["abshift"], {144: -2840.5, 160: 2840.5})
        updated = with_shift(source[144], values["abshift"][160])
        self.assertEqual(updated, source[160])
        self.assertEqual(source[144], control(60000))
        with self.assertRaisesRegex(ValueError, "invalid last gate"):
            with_shift(source[144], -60000)

    def test_last_gate_wall_response_removes_the_direct_cost_once(self):
        def trial(g):
            return dict(jobs=[dict(raw_close=800 if not g else 796.25, gap_ns=2250 if not g else 2170)],
                        publications=[], launch_ids=[104] if g else [108],
                        summary=dict(total_count=50000+3*g, d_last_head=900, tail_count=49100+3*g,
                                     gate_count=20000+g, consumer_count=1000, raw_end=800,
                                     exposed_pi_count=5000+2*g, other_count=0, polls=4))
        base = {k: dict(cases=[dict(gate_spans=[dict(after=i, count=10000+k)
                                                 for i in (15, 43, 71, 99)])]) for k in (144, 160)}
        runs = {name: {f"k{k}": trial(v) for k, v in pair.items()}
                for name, pair in offsets(base).items()}
        baseline = {f"k{k}": trial(0) for k in base}
        out = responses(runs, baseline, base)
        self.assertEqual(out["plus1000_k160"]["feedback"], 2000)
        self.assertEqual(out["minus4000_k144"]["feedback"], -8000)
        self.assertEqual(out["abshift_k160"]["added"], [104])
        self.assertEqual(out["abshift_k160"]["final_gap_change_ns"], -80)
        self.assertEqual(out["abshift_k160"]["removed"], [108])
        runs["abshift"]["k144"]["summary"]["consumer_count"] += 1
        with self.assertRaisesRegex(ValueError, "upstream"):
            responses(runs, baseline, base)

    def test_opposite_partition_never_includes_target_timings(self):
        def fixture(sources, order, bias):
            cases = []
            for j, k in enumerate(order):
                if k is not None:
                    cases.append(dict(case=f"k{k}_{j}", sources=list(sources), arm=f"k{k}",
                                      watch=dict(on=True), sp=dict(mode="tile"),
                                      sectors_per_descriptor=shape(k),
                                      consumer_spans=[dict(band=0, count=bias + k)],
                                      gate_spans=[dict(after=15, count=bias + k + 1)]))
            return dict(mode="image_c", timing_usable=True, trace_usable=True, clear=0x8003ae00,
                        files=[dict(offset=2448*(ord(i)-ord("a")+2)) for i in sources], cases=cases)
        base = fixture("abab", (144, 160, None, None, None, None, 160, 144), 0)
        alt = fixture("cdef", (144, 160, 160, 144), 1000)
        results = cross_profiles(base, alt)
        for k, calibrated in ((144, 1160), (160, 1144)):
            for mode, consumer, gate in (("gate", k, calibrated+1), ("bands", calibrated, k+1),
                                         ("both", calibrated, calibrated+1)):
                for entry in results[mode][k]["cases"]:
                    self.assertEqual(entry["consumer_spans"][0]["count"], consumer)
                    self.assertEqual(entry["gate_spans"][0]["count"], gate)
        alt["cases"][1]["arm"] = "k144"
        with self.assertRaisesRegex(ValueError, "wrong opposite"):
            cross_profiles(base, alt)

    def test_compute_transfer_does_not_take_launches_or_target_intervals(self):
        cases = [dict(arm=f"k{k}", case=f"k{k}_{i}", sources=list("abab"),
                      watch=dict(on=True), sp=dict(mode="tile"), sectors_per_descriptor=shape(k),
                      consumer_spans=[dict(band=0, count=i, start=42)], launch_ids=[101],
                      gate_spans=[dict(after=15, count=8)], transfers=[dict(end=105)])
                 for i, k in ((0, 144), (1, 160), (6, 160), (7, 144))]
        prior = dict(mode="image_c", timing_usable=True, trace_usable=True, clear=0x8003ae00,
                     files=[dict(offset=i) for i in (4896, 7344) * 2], cases=cases)
        costs = transfer_profiles(prior)
        expected = {"same": [1, 6], "pooled": [0, 7, 1, 6], "fixed": [0, 7]}
        for label, values in expected.items():
            self.assertEqual(costs[label][160]["cases"], [
                dict(arm="tile", consumer_spans=[dict(band=0, count=v)],
                     gate_spans=[dict(after=15, count=8)]) for v in values])
        prior["files"] = [dict(offset=i) for i in (9792, 12240, 14688, 17136)]
        with self.assertRaisesRegex(ValueError, "A/B"):
            transfer_profiles(prior)

    def test_distinct_decision_uses_the_prior_join_not_later_consumption(self):
        phys = dict(transfers=[dict(index=47, end=85), dict(index=47, end=100)],
                    poll_spans=[dict(lo=87, hi=90, reason="pi", head=18),
                                dict(lo=102, hi=112, reason="join", head=18),
                                dict(lo=200, hi=210, reason="consume", head=19)],
                    launch_ids=[], consumer_spans=[dict(start=115)]*48,
                    trace=dict(jobs=[dict(endpoint_count=[117, 120])]*19))
        result = decision(phys, 48, 160, True)
        self.assertEqual(result["poll_minus_raw"], [-18, -5])
        self.assertEqual(result["required"], 19)
        self.assertFalse(result["hit"])
        phys["launch_ids"] = [48]
        with self.assertRaises(ValueError):
            decision(phys, 48, 160, True)
        chip = dict(transfers=phys["transfers"], polls=[dict(kind=3, lo=121, hi=131, new=19)],
                    launch_ids=[48], jobs=[dict(raw_close=120)]*19)
        self.assertEqual(decision(chip, 48, 160, False)["poll_minus_raw"], [1, 11])

    def test_held_out_profile_leaves_poll_and_pi_decisions_to_chip(self):
        cases = [dict(arm=a, sectors_per_descriptor=shape(144),
                      preloads=[None]*8 if a == "resident" else [], observed_ticks=[123],
                      consumer_spans=[dict(band=0, start=123, count=80)],
                      gate_spans=[dict(after=15, start=1234, count=22)])
                 for a in ("tile", "resident", "resident", "tile")]
        raw = dict(mode="image_c", timing_usable=True, cases=cases)
        data = compute_profile(groups(raw)["resident"])
        self.assertEqual(data["cases"], [dict(arm="tile", consumer_spans=[dict(band=0, count=80)],
                                               gate_spans=[dict(after=15, count=22)])]*2)
        self.assertEqual(paired(dict(tile=dict(delta=dict(total_count=7)),
                                     resident=dict(delta=dict(total_count=10)))), {"total_count": -3})
        cases[2]["preloads"].pop()
        with self.assertRaises(ValueError):
            groups(raw)

    def test_activation_placement_and_width(self):
        spans = [dict(band=b, count=40000, calls=24 if b % 28 < 16 else 16) for b in range(112)]
        case = dict(consumer_spans=spans, sectors_per_descriptor=shape(144),
                    gate_spans=[dict(after=b, count=30000) for b in range(15, 112, 28)])
        reduced = transform(case, 100, 300)
        self.assertEqual([b["count"] for b in reduced["consumer_spans"]],
                         ([37900] + [37600]*15 + [38400]*12)*4)
        self.assertEqual([g["count"] for g in reduced["gate_spans"]], [30200]*4)
        self.assertEqual(spans[0]["count"], 40000)
        spans[44]["calls"] = 24
        with self.assertRaises(ValueError):
            transform(case, 100, 300)

    def test_resident_rate_uses_the_unchanged_probe_schedule(self):
        modes = ["retimed", "resident", "adjusted"]
        dense = dict(timing_usable=True, mode="image_c", cases=[dict(mode=m) for m in modes + modes[::-1]],
                     retimed=dict(tile_launches=3072, compute_without_probe=4000000, activation_count=200),
                     resident=dict(tile_launches=3072, compute_without_probe=3692800, activation_count=500))
        self.assertEqual(dense_costs(dense), (100, 300))
        dense["mode"] = "fallback"
        with self.assertRaises(ValueError):
            dense_costs(dense)

    def test_constant_length_center_keeps_full_k204_edges(self):
        self.assertEqual(shape(1), shape(144))
        self.assertNotEqual(shape(2), shape(204))
        for k in (144, 160, 176, 204, 256):
            cuts = shape(k)
            self.assertEqual(cuts[1:9], (256,)*8)
            self.assertEqual(sum(cuts), 2448)
            self.assertEqual(sum(cuts[:6]), k+1280)
            self.assertTrue(all(1 <= n <= 256 for n in cuts))
        for k in (-1, 3, 143, 257):
            with self.assertRaises(ValueError):
                shape(k)
        a = dict(trace=dict(jobs=[dict(job=i, dat_ns=3000+i) for i in range(10)]))
        b = dict(jobs=10, trace=dict(jobs=[dict(job=i, dat_ns=4000+i) for i in range(10)]))
        self.assertEqual(average_dat([a, b], 10), [3500+i for i in range(10)])
        with self.assertRaises(ValueError):
            average_dat([b], 10)
        b["trace"]["jobs"][5]["job"] = 4
        with self.assertRaises(ValueError):
            average_dat([a, b], 10)

    def test_isolated_transfers_only_dat_by_actual_file_offset(self):
        receipt = dict(mode="image_c", timing_usable=True, trace_usable=True, cases=[], files=[])
        for n, source in enumerate("abcdef"):
            receipt["files"].append(dict(bundle=source, offset=(n+2)*2448))
            for a, k in enumerate((144, 160, 160, 144)):
                jobs = [dict(job=i, dat_ns=22030+(length-1)*20940+20*(100*n+2*a+i+1))
                        for i, length in enumerate(shape(k))]
                receipt["cases"].append(dict(source=source, k=k, arm=a, unit=256, tail=400-k,
                                             jobs=10, trace=dict(jobs=jobs)))
        for seq, expected in [("abab", [0, 1, 0, 1]), ("cdef", [2, 3, 4, 5])]:
            for k in (144, 160):
                self.assertEqual(isolated_service(receipt, seq, k),
                                 [n*100+i+4 for n in expected for i in range(10)])
        receipt["files"][5]["offset"] -= 1
        with self.assertRaises(ValueError):
            isolated_service(receipt, "cdef", 160)
        receipt["cases"][0]["tail"] -= 1
        with self.assertRaises(ValueError):
            isolated_service(receipt, "abab", 144)

    def test_phase_comparison_pairs_before_scoring_poll_lag(self):
        common = dict.fromkeys(("total_count b_pub a_end consumer_count gate_count exposed_pi_count "
                                "b_first_pi b_last_head tail_count polls look_count b_end c_pub "
                                "c_first_head c_first_ready c_end d_last_head").split(), 20)
        pub = dict(first=0, band=0, ack_sectors=0, head=0, start=0, end=3)
        model = dict(summary=common, plan=dict(partition=144), transfers=[dict(end=10)],
                     publications=[pub], launch_ids=[7, 8],
                     jobs=[dict(job=i, dat_ns=80, gap_ns=90, observed=20, raw_close=18) for i in range(40)])
        cases = []
        for idx, shift in [(0, -2), (7, 4)]:
            jobs = [dict(job=i, dat_ns=100, gap_ns=110, endpoint_count=[16+shift, 18+shift],
                         observed_count=20+shift) for i in range(40)]
            cases.append(dict(common, arm="k144", case=f"k144_{idx}", watch={"on": 1},
                              sectors_per_descriptor=shape(144), trace=dict(jobs=jobs),
                              observed_ticks=[20+shift]*40, launch_ids=[7, 9], first_ready=15,
                              d_last_head=20+shift, publications=[pub]))
        capture = dict(cases=cases, trace_usable=True)
        m = residuals(model, capture, 144)["metrics"]
        self.assertEqual((m["raw_lo"], m["raw_hi"], m["read_lag_lo"], m["read_lag_hi"]), (-1, 1, 0, 2))
        self.assertEqual((m["launch_misses"], m["pub_band_misses"]), (4, 0))
        self.assertEqual((m["dat_delta"], m["gap_delta"]), (37.5, 36.5625))
        cases[1]["case"] = "k144_0"
        with self.assertRaises(ValueError):
            residuals(model, capture, 144)

    def test_partition_boundary_is_inclusive_and_ack_is_local(self):
        for shape, sector, second in zip(guest.PARTITIONS, (1382, 1424, 1479), (2, 2, 1)):
            ends = tuple(accumulate(n*512 for n in shape))
            width = len(shape)
            self.assertEqual(guest.fence(1, ends), second)
            self.assertEqual(guest.fence(111, ends), 4*width)
            self.assertEqual(guest.batches(4, False, width)[-1], (3*width+6, width-6))
            for j in range(1, 4):
                first = j*width
                guest.check_reuse(first, 6, 28*j-5, first-2, sector*512, False, ends)
                for old, ack in ((first-3, sector*512), (first-2, sector*512-1)):
                    with self.assertRaises(ValueError):
                        guest.check_reuse(first, 6, 28*j-5, old, ack, False, ends)
                with self.assertRaises(ValueError):
                    guest.check_reuse(first+6, width-6, 28*j, first, guest.WINDOW-1, False, ends)
                self.assertFalse(guest.launch_allowed(28*j-1, first+6, True, False, 4, ends))

    def test_partition_price_retains_every_sector(self):
        values = [22030+(n-1)*20940+20*15000 for n in guest.HYBRID]
        for shape in guest.PARTITIONS:
            cut = recut(values, guest.HYBRID, shape)
            self.assertAlmostEqual(sum(cut), sum(values)-(11-len(shape))*COST_NS, places=5)
            self.assertEqual(len(media_prices(shape, cut*4)), len(shape)*4)
        self.assertEqual(media_prices(guest.HYBRID, values*4), [15000]*44)
        with self.assertRaises(ValueError):
            recut(values, guest.HYBRID, (255,)*10)
        with self.assertRaises(ValueError):
            media_prices(guest.PARTITIONS[1], values*4)

    def test_partition_needs_matching_layout_and_job_count(self):
        for rows in (["GUEST_PARTITION,0"], ["GUEST_PARTITION,1", "GUEST_PARTITION,2"],
                     ["GUEST_PARTITION,1", "SDPLAN,40,17508,4,450,44,9792,5"],
                     ["SDPLAN,40,17508,4,450,40,9792,5"]):
            with self.assertRaisesRegex(ValueError, "partition|job count"):
                guest.parse(rows, guest=True)

    def test_slow_contrast_combines_intervals_in_each_block(self):
        def arm(label, start):
            return [dict(case=label+str(i), block=i, watch=dict(on=True), trace=dict(tick_ns=320, jobs=[
                dict(endpoint_count=(start-3, start+5), observed_count=start+12,
                     gap_ns=320*start) for _ in range(44)])) for i in range(2)]
        model = dict(jobs=[dict(raw_close=100, gap_ns=320) for _ in range(44)])
        rows = slow_contrasts(model, model, arm("chain", 94), arm("pair", 100))
        self.assertEqual(rows[0]["d11"]["advance"], [-2, 14])
        self.assertEqual(rows[1]["d11"]["extra_poll_lag"], [-8, 8])
        self.assertEqual(rows[1]["b11_c1"]["residual_ns"], [1280, 2560])

    def test_coarse_trace_common_phase_and_order(self):
        edges = [(100, 1), (131, 3), (201, 2), (233, 0)]
        bins = [(0, 1), (0, 3), (3, 2), (4, 0)]
        self.assertEqual(verify_changes(edges, bins, 32), 31)
        for invalid in (bins[1:], [(0, 3), (0, 1)]+bins[2:], bins[:3]+[(3, 0)]):
            with self.assertRaises(ValueError):
                verify_changes(edges, invalid, 32)
        with self.assertRaises(ValueError):
            verify_changes(edges, bins, 1)

    def test_pair_barrier_and_cold_chain(self):
        arms = [(0, 11), (11, 6), (17, 5)]
        end = [(33, 6), (39, 5)]
        self.assertEqual(guest.batches(4, True), arms+[(22, 11)]+end)
        self.assertEqual(guest.batches(4, False), arms+[(22, 6), (28, 5)]+end)
        chunks = list(guest.chunks(4))
        self.assertEqual(len(chunks), 148)
        for i in range(4):
            self.assertEqual(chunks[37*i], (28*i, 0, 52224))
            self.assertEqual(guest.fence(28*i+27), (i+1)*11)
            self.assertFalse(guest.launch_allowed(28*i+27, 44, True, False, 4))
        self.assertTrue(guest.launch_allowed(110, 44, True, False, 4))
        guest.check_reuse(22, 6, 48, 20, 1382*512, False)
        guest.check_reuse(22, 11, 56, 22, guest.WINDOW, True)
        for args in ((22, 6, 48, 19, guest.WINDOW, False),
                     (22, 6, 48, 20, 1382*512-1, False),
                     (22, 11, 55, 22, guest.WINDOW, True),
                     (39, 5, 84, 33, guest.WINDOW-1, False)):
            with self.subTest(args=args), self.assertRaises(ValueError):
                guest.check_reuse(*args)

    def test_late_launch_hides_only_the_remainder(self):
        self.assertEqual(guest.joined_overlap(25, 85, 100, 100), 60)
        self.assertEqual(guest.joined_overlap(75, 135, 100, 135), 25)
        self.assertEqual(guest.joined_overlap(25, 25, 100, 100), 0)
        with self.assertRaises(ValueError):
            guest.joined_overlap(75, 135, 100, 100)

    def test_quad_score_uses_last_expert_and_requires_all_releases(self):
        base = dict(total_count=100, b_pub=3, a_end=24, consumer_count=61, gate_count=6,
                    exposed_pi_count=15, b_first_pi=25, b_last_head=44, tail_count=4,
                    polls=45, look_count=8, b_end=50, c_pub=51, c_first_head=53,
                    c_first_ready=54, c_end=75, d_last_head=96)
        model = dict(summary=base, transfers=[dict(end=26)]*148, launch_ids=[],
                     jobs=[dict(observed=i) for i in range(44)])
        pred = dict(runs={"watch-pair": model, "watch-chain": model})
        cases = []
        for name in ("pair0", "chain1", "chain2", "pair3"):
            arm = name[:-1]
            case = dict(base, case=name, arm=arm, b_first_ready=26, observed_ticks=list(range(44)),
                        launch_ids=[])
            if arm == "chain":
                case.update(total_count=85, d_last_head=78, b_last_head=46, c_pub=42)
            cases.append(case)
        actual = dict(mode="image_c", timing_usable=True, cases=cases,
                      summary={c["arm"]: c for c in cases})
        result = score(pred, actual)["residuals"]["watch-chain"]
        self.assertNotIn("traces", result)
        self.assertEqual(result["delta"]["head_shift"], -18)
        self.assertEqual(result["delta"]["saving"], 15)
        self.assertEqual(result["delta"]["c_pub_shift"], -9)
        cases[1]["observed_ticks"].pop()
        with self.assertRaises(ValueError):
            score(pred, actual)

    def test_mid_read_rejected_outside_enabled_tile(self):
        sim, lines, spans = serial()
        with patch.object(guest, "parse", return_value=sim):
            for option in ("GUEST_MID_TILE,6", "GUEST_MID_TILE,24"):
                with self.subTest(option=option), self.assertRaises(ValueError):
                    guest.decode([option]+lines, spans)
            with self.assertRaises(ValueError):
                guest.decode([s.replace("GW_POLL,0,", "GW_POLL,4,") for s in lines], spans)

    def test_bridge_observed_frontier(self):
        self.assertFalse(guest.launch_allowed(27, 11, True, True))
        self.assertFalse(guest.launch_allowed(27, 12, True, False))
        self.assertTrue(guest.launch_allowed(27, 12, True, True))
        self.assertFalse(guest.launch_allowed(55, 22, True, True))
        for i in range(55):
            self.assertEqual(guest.launch_allowed(i, 22, True, False), i != 27)
            self.assertFalse(guest.launch_allowed(i, 22, False, True))

    def test_difference_residuals(self):
        sim, lines, spans = serial()
        with patch.object(guest, "parse", return_value=sim):
            run = guest.decode(lines, spans)
        pred = {"runs": {"watch-within": run, "watch-bridge": run}}
        cases = []
        for arm, change in (("within", 0), ("bridge", -30)):
            case = dict(run["summary"], arm=arm, case=arm+"0", watch=dict(on=1),
                        launch_ids=[], observed_ticks=[j["observed"] for j in run["jobs"]],
                        b_first_ready=run["transfers"][37]["end"], handoff=dict(b6_b7_ns=2))
            case["total_count"] += 100 + change
            case["b_last_head"] -= change
            cases.append(case)
        measured = dict(mode="image_c", timing_usable=True, trace_usable=True,
                        cases=cases, summary={c["arm"]: c for c in cases})
        with patch(__package__ + ".publication.compare_raw", return_value={}):
            actual = score(pred, measured)["residuals"]["watch-bridge"]["delta"]
        self.assertEqual((actual["total_count"], actual["wall_shift"], actual["head_shift"]), (70, -30, 30))
        measured["trace_usable"] = False
        with self.assertRaises(ValueError):
            score(pred, measured)

    def test_geometry(self):
        parts = list(guest.chunks())
        self.assertEqual(len(parts), 74)
        self.assertEqual(sum(n for _, _, n in parts), 2506752)
        self.assertEqual(parts[37], (28, 0, 52224))
        self.assertTrue(all(a % 131072 + n <= 131072 for _, a, n in parts))
        self.assertEqual([guest.fence(i) for i in (0, 27, 28, 51, 55)], [1, 11, 12, 21, 22])

    def test_boundary_poll(self):
        guest.poll_window([10, 20], 15, 23, 0, 1, 2)
        guest.poll_window([10, 20], 15, 23, 0, 2, 2)
        for head, lo, hi in [(2, 9, 18), (0, 12, 16)]:
            with self.assertRaises(ValueError):
                guest.poll_window([10, 20], lo, hi, 0, head, 2)

    def test_compute_only_profile(self):
        control = dict(arm="gated", consumer_spans=[dict(band=i, count=(i+1)*30) for i in range(56)],
                       gate_spans=[dict(after=i, count=i*30) for i in (15, 43)])
        r = dict(mode="image_c", timing_usable=True, cases=[control])
        spans = list(profile(r, "gated", True))
        self.assertEqual(spans[0][1:], spans[28][1:])
        self.assertEqual(spans[15][2], 43*64)
        self.assertEqual(sum(s[2] > 0 for s in spans), 2)
        r["timing_usable"] = False
        with self.assertRaises(ValueError):
            list(profile(r, "gated"))

    def test_full_profile_does_not_repeat_the_first_pair(self):
        case = dict(arm="tile", consumer_spans=[dict(band=i, count=30*(i+1)) for i in range(112)],
                    gate_spans=[dict(after=i, count=i*30) for i in (15, 43, 71, 99)])
        data = dict(mode="image_c", timing_usable=True, cases=[case])
        spans = list(profile(data, "tile"))
        self.assertEqual(spans[111], (111, 112*64, 0))
        self.assertEqual(spans[71], (71, 72*64, 71*64))
        with self.assertRaises(ValueError):
            list(profile(data, "tile", repeat_second=True))
        case["gate_spans"].pop()
        with self.assertRaisesRegex(ValueError, "missing gated"):
            list(profile(data, "tile"))

    def test_four_window_service_and_matched_costs(self):
        jobs = [dict(job=i, dat_ns=22030+20940*(n-1)+20*(3000+i))
                for i, n in enumerate(guest.HYBRID*4)]
        chain = dict(arm="chain", watch=dict(on=True), trace=dict(jobs=jobs))
        watch = dict(mode="image_c", timing_usable=True, trace_usable=True,
                     cases=[chain, dict(chain, arm="pair"), chain])
        latencies = card_service(watch, "chain", windows=4)
        self.assertEqual(latencies, list(range(3000, 3044)))
        split = dict(watch, files=[dict(offset=4896), dict(offset=7344)],
                     cases=[dict(source=s, unit=u, groups=[0]*8,
                                 center_dat_ns=100000+(0 if u == 256 else extra)*8)
                            for s, extra in (("a", 1100), ("b", 1120)) for u in (256, 128)]*2)
        charges = prices(split, latencies)
        self.assertEqual([charges[i] for i in (2, 13, 24, 35)], [3001, 3011, 3023, 3033])
        self.assertEqual(sum(v > 0 for v in charges), 28)
        with self.assertRaises(ValueError):
            prices(split, latencies[:-1])
        jobs.pop()
        with self.assertRaises(ValueError):
            card_service(watch, "chain", windows=4)

    def test_trace_comparison_separates_recorder_states(self):
        data = dict(mode="image_c", timing_usable=True, trace_usable=True,
                    files=[dict(offset=o) for o in [4896, 7344]*2],
                    cases=[dict(arm="tile", watch=dict(on=0))]*4)
        with self.assertRaisesRegex(ValueError, "recorder state"):
            compare_chain({}, data, "tile")
        stats = residual_metrics("t", dict(delta={"total_count": -1}, head_mae=20, launches={
            "tile1": dict(added=[75], missing=[79]), "tile2": dict(added=[], missing=[])}))
        self.assertEqual(stats, dict(t_total_count=-1, t_head_mae=20, t_added=1, t_missing=1))

    def test_service_by_job_and_dispatch(self):
        jobs = [dict(job=i, dat_ns=22030+20940*(n-1)+20*(17000+i))
                for i, n in enumerate(guest.HYBRID*2)]
        idle = [dict(reason="idle", lo=2600*i, hi=2600*i+200) for i in range(3)]
        arm = dict(watch=dict(on=1), arm="look", trace=dict(jobs=jobs), poll_spans=idle,
                   transfers=[], exposed_pi_count=0, unmarked_count=2400*3+700*56,
                   observe_count=600)
        control = dict(mode="image_c", trace_usable=True, timing_usable=True, cases=[arm]*4)
        settings = calibrate(control)
        self.assertEqual(settings["latencies"], list(range(17000, 17022)))
        self.assertEqual((settings["turn"], settings["work"], settings["poll"]), (120, 1373, 209))
        jobs[0]["job"] = 5
        with self.assertRaises(ValueError):
            calibrate(control)

    def test_serial_and_rejected_mutations(self):
        sim, lines, spans = serial()
        with patch.object(guest, "parse", return_value=sim):
            result = guest.decode(lines, spans)
            self.assertEqual(result["summary"]["exposed_pi_count"], 74*20*guest.C)
            for old, new in (("GW_PUB,11,6,14,11,731136", "GW_PUB,11,6,14,11,600000"),
                             ("GW_PI,28,0,52224", "GW_PI,28,0,65536"),
                             ("GW_PI,28,0,52224,0", "GW_PI,28,0,52224,1"),
                             ("GW_POLL,0", "GW_POLL,2"), ("GW_CONSUME,0,", "GW_CONSUME,1,")):
                broken = [s.replace(old, new) for s in lines]
                self.assertNotEqual(lines, broken)
                with self.subTest(old=old), self.assertRaises(ValueError):
                    guest.decode(broken, spans)
            with self.assertRaises(ValueError):
                guest.decode(lines[:-1], spans)
