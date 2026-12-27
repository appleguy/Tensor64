"""Synthetic event tests. Run as codesign.event_sim.sc64_tail.test_analyze."""
import unittest

from .analyze import TAIL, _arm, _fields, _recorder_edges, parse, retire
from .phase_follow import expected_joins, matched_costs
from .calibrate import HYBRID, fit
from .continuation import directed, prices


def sample(index, n, collector=0, response=10, card=7):
    raw = 100*(index+1)
    end = raw+collector
    stop = [end+3, end+4, end+response, end+card] if n > 1 else [-1]*4
    ready = max(end, *stop)
    return _fields(TAIL, [40, 1, 0, index, n, raw-76, raw-80, raw, raw-77, raw-3,
                          end, end, end, 256*n, 16, 0, *stop, ready+1, ready+2, 0])


class RetirementTest(unittest.TestCase):
    def test_continuation_low_half_carry(self):
        # Two jobs straddle a 16-bit sector boundary. Accept only the
        # incremented upper half, even when the low word matches.
        reads = []
        for i, joined in enumerate((2, 2, 1, 0, 0, 1, 2, 1, 1, 2, 0, 2, 1)):
            status = {4: "df000003", 5: "df010003", 6: "df020003"}.get(i, "80030003")
            cmds = (2, 2, 4, 5, 2, 2, 2, 4, 4, 2, 5, 2, 4)[i]
            reads.append(f"FOLLOW_TEST,{i},{status},{joined},{cmds},{cmds//2},0")
        tail = [f"FOLLOW_CANCEL,{i},1,1,0,0" for i in range(8)]
        tail += ["FOLLOW_TIMEOUT,ef010003,1", "FOLLOW_CLEAN"]
        for n in (11, 13):
            log = reads[:n]+[f"FOLLOW_TEST_DONE,{n}"]+tail
            self.assertEqual(directed(log)["directed_reads"], n)
        for i in (11, 12):
            wrong = list(log)
            wrong[i] = reads[23-i].replace(f"TEST,{23-i},", f"TEST,{i},")
            with self.subTest(index=i), self.assertRaisesRegex(ValueError, "retirement"):
                directed(wrong)

    def test_adjacent_read_preserves_collector_fence(self):
        row = sample(1, 256, collector=9)
        row.update(request=-1, stop=-1, cmd_start=-1, cmd_end=-1, card_end=-1,
                   head=210, status=211, stalls=17)
        shared = dict(incoming=True, outgoing=True)
        result = retire(row, **shared)
        self.assertEqual((result["collect_ticks"], result["stop_ticks"], result["status_ticks"]),
                         (9, 0, 11))
        for k, v in (("request", 124), ("stop", 212), ("stalls", 16), ("head", 209),
                     ("status", 210), ("writes", 65535)):
            with self.subTest(field=k), self.assertRaises(ValueError):
                retire({**row, k: v}, **shared)
        with self.assertRaisesRegex(ValueError, "CMD17"):
            retire(sample(0, 1), incoming=True)

    def test_type5_sd_clock_release_after_two_word_trace(self):
        self.assertEqual(_recorder_edges([(100, 4), (107, 6), (108, 2), (125, 3)]),
                         [(100, 4), (107, 6), (111, 2), (125, 3)])
        with self.assertRaisesRegex(ValueError, "coalesced"):
            _recorder_edges([(100, 4), (101, 6), (103, 2)])

    def test_continuation_matches_compact_command_width(self):
        self.assertEqual(expected_joins(10, 3), [i for i in range(40) if i%10])
        self.assertEqual(expected_joins(11, 2), [i for i in range(44) if 2 <= i%11 <= 8])
        with self.assertRaisesRegex(ValueError, "protected cut"):
            parse(["FOLLOW_PLAN,3,50", "GUEST_PARTITION,144", "SDPLAN,40,1000,4,450,40,9792,5"]
                  + ["SDTAIL," + ",".join(["0"]*23)]*9 + ["FOLLOW_JOIN,10,800"], guest=True)

    def test_matched_price_is_source_and_position_specific(self):
        split = dict(mode="image_c", trace_usable=True, timing_usable=True,
                     files=[dict(offset=x) for x in (4896, 7344)], cases=[])
        for src in ("a", "b"):
            for cut in (0, 96, 96, 0):
                values = [dict(sector=144+256*i,
                               dat_ns=5000000+(1080+20*i+(2000 if src == "b" else 0) if cut else 0))
                          for i in range(8)]
                split["cases"].append(dict(source=src, k=144, cut=cut, jobs=18 if cut else 10, groups=values))
        paid, notes = matched_costs(split, 144, 96, [102]*40)
        self.assertEqual(paid[:10], [0, 0, 101, 100, 99, 98, 97, 96, 95, 0])
        self.assertEqual(paid[10:20], [0, 0, 1, 0, 0, 0, 0, 0, 0, 0])
        self.assertEqual([c["job"] for c in notes["clipped"]], [14,15,16,17,18,34,35,36,37,38])
        self.assertEqual(paid[:20], paid[20:])

    def test_continuation_policy_boundaries(self):
        plan = ["FOLLOW_PLAN,2,0", "SDPLAN,40,1000,4,450,44,9792,5"]
        with self.assertRaisesRegex(ValueError, "protected cut"):
            parse(plan + ["FOLLOW_JOIN,1,100"], guest=True)
        with self.assertRaisesRegex(ValueError, "unexpected continuation"):
            parse(plan + ["FOLLOW_JOIN,2,100"], guest=True)
        with self.assertRaisesRegex(ValueError, "unexpected continuation"):
            parse(plan)

    def test_split_sensitivity_uses_only_the_seven_internal_cuts(self):
        cases = [dict(source=source, unit=size, groups=[{}]*8,
                      center_dat_ns=42_000_000 + (8*added if size == 128 else 0))
                 for source, added in (("a", 301080), ("b", 281080))
                 for size in (256, 128, 128, 256)]
        split = dict(cases=cases, files=[dict(offset=n) for n in (4896, 7344)],
                     mode="image_c", trace_usable=True, timing_usable=True)
        self.assertEqual(prices(split, [17000]*22),
                         [0, 0]+[2000]*7+[0]*4+[3000]*7+[0, 0])
        with self.assertRaisesRegex(ValueError, "matched command"):
            prices({**split, "trace_usable": False}, [17000]*22)

    def test_only_exposed_card_wait(self):
        self.assertEqual(retire(sample(0, 1))["status_ticks"], 2)
        self.assertEqual(retire(sample(0, 68, 9))["status_ticks"], 21)
        job = retire(sample(0, 68, 9, card=15))
        self.assertEqual((job["collect_ticks"], job["busy_exposed_ticks"], job["status_ticks"]),
                         (9, 5, 26))

    def test_reject_leading_head_or_premature_last_write(self):
        for key in ("head", "status", "last_write", "writes", "cmd_start", "stop"):
            row = sample(1, 16)
            row[key] -= 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                retire(row)

    def test_recorder_clock_relative_to_internal_edges(self):
        plan = dict(jobs=3, sectors=85, busy=40)
        jobs = [sample(i, n) for i, n in enumerate((1, 16, 68))]
        # The synthetic edges are three ticks apart, one less than two
        # acknowledged 16-bit writes. The second record waits one tick.
        changes = [(j[k]-9+wait, value) for j in jobs for k, value, wait in
                   (("dat_on", 2, 0), ("dma_on", 3, 1), ("dma", 2, 0), ("dat", 0, 1))]
        result = dict(shared=1, pi=0, status=0x80030003, jobs=3, stops=2, commands=5,
                      mismatch=0, reads=0, bad=0, violations=0, minfill=99)
        self.assertEqual(len(_arm(plan, jobs, changes, [16, 12, 2], result)["jobs"]), 3)
        changes[-1] = (changes[-1][0]+1, 0)
        with self.assertRaisesRegex(ValueError, "relative clock"):
            _arm(plan, jobs, changes, [16, 12, 2], result)

    def test_partial_log_rejected(self):
        with self.assertRaisesRegex(ValueError, "terminal"):
            parse(["SDPLAN,40,3000,4,450,3,85,8"])

    def test_effective_delay_is_per_job(self):
        jobs = [dict(job=i, dat_ns=22030+20940*(n-1)+300000, gap_ns=2170 if i else None)
                for i, n in enumerate(HYBRID)]
        estimate = fit(dict(cases=[dict(trace=dict(jobs=jobs))]))
        self.assertEqual((estimate["lat"], estimate["ncr"]), (15000, 5))
