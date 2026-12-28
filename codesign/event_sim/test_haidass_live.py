"""Local checks on tiny records and schedules. No model or external data."""
from dataclasses import replace
import unittest

from . import haidass_live as live
from .cart_schedule import EarlySD, StagedRead, early_issue
from .resource_dag import Task, schedule_tasks


class HaidassLive(unittest.TestCase):
    def test_last_prediction_does_not_grow_kv(self):
        counts, median = live.visits([dict(id="a", prompt=125, generated=3),
                                      dict(id="b", prompt=126, generated=2),
                                      dict(id="c", prompt=127, generated=1)])
        self.assertEqual(counts, {126: 1, 127: 2})
        self.assertEqual(median, dict(id="a", prompt=125, generated=3, step=3, live=127))
        for bad in ([dict(id="wide", prompt=126, generated=3)],
                    [dict(id="empty", prompt=1, generated=0)],
                    [dict(id="same", prompt=1, generated=2)] * 2):
            with self.assertRaises(ValueError):
                live.visits(bad)

    def test_current_append_moves_but_spill_stride_does_not(self):
        layout = dict(spill_scratch_bytes=135168, spill_layers=2)
        origin = 4242432
        first = live.costs(layout, origin, 1)
        self.assertEqual(first["spill_read"], [0, 0])
        self.assertEqual(first["spill_write"], [1080, 1080])
        for n in (20, 39, 127, 128):
            c = live.costs(layout, origin, n)
            self.assertEqual(c["qk"], [live.ticks(512*n/14.804)] * 31)
            self.assertEqual(c["softmax"], [live.ticks(24 + 2*n)] * 31)
            self.assertEqual(c["spill_read"][1], live.spill_cost(origin+135168, 1056*(n-1)))
            self.assertEqual(c["spill_write"][1],
                             live.spill_cost(origin+135168 + 1056*(n-1), 1056))
        with self.assertRaises(ValueError):
            live.costs(layout, origin, 129)
        self.assertEqual(live.spill_cost(live.PAGE-512, 1056), 1080 + 76)

    def test_prefixes_preserve_sector_padding_and_readers(self):
        tr = {k: dict(size=600, sd_bank_offset=0, sd_offset=i*1024)
              for i, k in enumerate("abcde")}
        batches = [StagedRead(k, 1024, ((k, 600),), ("embedding.sd",)) for k in tr]
        mapped, group = live.regroup(tr, batches, 2, 256)
        self.assertEqual([b.job_ends for b in group], [(1024, 2048), (1024, 2048), (1024,)])
        self.assertEqual([mapped[k]["sd_bank"] for k in tr], [0, 0, 1, 1, 0])
        self.assertEqual(mapped["d"]["sd_bank_offset"], 1024)
        self.assertEqual(mapped["d"]["sd_offset"], 3072)
        self.assertEqual(group[1].readers, (("c", 600), ("d", 1624)))
        self.assertNotIn("sd_bank", tr["a"])
        with self.assertRaises(ValueError):
            live.regroup(tr, [batches[0], replace(batches[1], address_after=())], 1, 256)

    def test_full_and_prefix_have_equal_media_service(self):
        base = [Task("a", 4000, ("pi",)), Task("b", 3000, ("pi",), ("a",))]
        batches = [StagedRead("r", 2048, (("a", 600), ("b", 1624)), job_ends=(1024, 2048))]
        results = []
        for prefix in (True, False):
            work, _, ready = early_issue(base, batches, EarlySD(1, live.PAGE, prefix=prefix))
            plan = schedule_tasks(work, live.RESOURCES)
            self.assertEqual(ready["a"] == ready["b"], not prefix)
            results.append(plan)
        self.assertEqual(results[0].resource_busy_ticks["sd"], results[1].resource_busy_ticks["sd"])
        self.assertEqual(results[1].makespan_ticks - results[0].makespan_ticks, 4000)

    def test_reuse_wait_accounts_only_for_idle_sd_between_refills(self):
        base = [Task("a", 3000, ("pi",)), Task("r0", 10, ("rsp",), ("a",)),
                Task("b", 2000, ("pi",), ("r0",)), Task("r1", 10, ("rsp",), ("b",))]
        batches = [StagedRead(k, 512, ((k, 512),)) for k in ("a", "b")]
        transfers = {k: dict(staging_offset=0, size=512, reader=f"r{i}")
                     for i, k in enumerate(("a", "b"))}
        for n in (1, 2):
            work, leases, ready = early_issue(base, batches, EarlySD(n, live.PAGE))
            plan = schedule_tasks(work, live.RESOURCES)
            values, ring, peak = live.account(plan, leases, live.markers(base, batches, ready),
                                              dict(ring_bytes=512), transfers,
                                              dict(stage_bases=[i*live.PAGE for i in range(n)]))
            self.assertEqual((ring, peak), (512, n))
            self.assertEqual(values["slot_stall"], 3000 if n == 1 else 0)
            self.assertEqual(values["staged_sd"], values["sd"])
            self.assertEqual(values["other_gap"], 0)

    def test_trace_overlap_uses_intersection_and_union(self):
        plan = schedule_tasks([Task("a", 8, ("pi", "cpu")), Task("b", 5, ("sd",)),
                               Task("c", 6, ("rsp",), ("b",))], live.RESOURCES)
        tr = live.timeline("test", {}, plan, {})
        self.assertEqual(tr["overlap_ticks"], dict(any=11, pi_rsp=3, pi_sd=5, rsp_sd=0))
        self.assertEqual(tr["ticks"], 11)


if __name__ == "__main__":
    unittest.main()

# Author · sample_span · Codex GPT-6 · 01a2b878-6b59-7333-927c-268e757af7c1 · trial-dlq.12.45.24.18
