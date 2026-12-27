from dataclasses import replace
import unittest

from .cart_schedule import EarlySD, RESOURCES, StagedRead, early_issue, staging_metrics
from .buffer_replay import cart_buffers, peak_live
from .buffer_search import Option, optimize
from .resource_dag import Task, schedule_tasks


class EarlySDTest(unittest.TestCase):
    def test_replay_feeds_single_and_double_buffer_search(self):
        menu = []
        for slots in (1, 2):
            tasks, refills, ready = early_issue(
                self.base, self.batches, replace(self.policy, slots=slots, retry_us=50))
            plan = schedule_tasks(tasks, RESOURCES)
            spans = {s.name: s for s in plan.spans}
            live = cart_buffers(spans, refills, addresses=(0, 2048))
            self.assertEqual(live[0].lease.begin, spans["a.post"].start)
            self.assertEqual(live[0].lease.end, spans["p1"].end)
            self.assertEqual(live[1].address, (slots - 1) * 2048)
            count, _, owners = peak_live(live)["cart"]
            self.assertEqual(len(owners), slots)
            self.assertEqual(count, slots)
            self.assertEqual(staging_metrics(self.base, plan, refills, ready)["peak_cart_slots"], slots)
            menu.append(Option(str(slots), plan.makespan_ticks, tuple(b.lease for b in live)))
        self.assertLess(menu[1].cost, menu[0].cost)
        for slots in (1, 2):
            choice = optimize([menu], {"cart": slots})
            self.assertEqual(choice.choices, (menu[slots-1],))

    def setUp(self):
        self.base = [
            Task("route", 10, ("cpu",)),
            Task("hot", 30_000, ("pi",)),
            Task("p0", 10_000, ("pi",), ("hot",)),
            Task("p1", 20_000, ("pi",), ("p0",)),
            Task("p2", 10_000, ("pi",), ("p1",)),
        ]
        self.batches = [
            StagedRead("a", 2048, (("p0", 1024), ("p1", 2048)), ("route",)),
            StagedRead("b", 1024, (("p2", 1024),), ("route",)),
        ]
        self.policy = EarlySD(2, 2048, job_bytes=1024, command_us=0, rate=1,
                              publish_us=1, observe_us=1)

    def run_schedule(self, policy):
        tasks, leases, ready = early_issue(self.base, self.batches, policy)
        result = schedule_tasks(tasks, RESOURCES)
        return result, staging_metrics(self.base, result, leases, ready)

    def test_address_gate_pi_idle_controls_and_independent_media(self):
        plan, metrics = self.run_schedule(self.policy)
        post, hot, sd = map(plan.span, ("a.post", "hot", "a.sd.1024"))
        self.assertGreaterEqual(post.start, plan.span("route").end)
        self.assertGreaterEqual(post.start, hot.end)
        self.assertGreaterEqual(sd.start, post.end)
        first, second = plan.span("p0"), plan.span("a.sd.2048")
        self.assertLess(first.start, second.end)
        self.assertLess(second.start, first.end)
        self.assertGreaterEqual(first.start, plan.span("a.head.1024").end)
        self.assertEqual(metrics["checked_leases"], 2)

    def test_slot_lease_waits_for_every_pi_reader(self):
        one, one_metrics = self.run_schedule(replace(self.policy, slots=1))
        two, two_metrics = self.run_schedule(self.policy)
        self.assertGreaterEqual(one.span("b.post").start, one.span("p1").end)
        self.assertLess(two.span("b.post").start, two.span("p1").end)
        self.assertGreater(one.makespan_ticks, two.makespan_ticks)
        self.assertGreater(one_metrics["pi_release_wait_ticks"], two_metrics["pi_release_wait_ticks"])

    def test_full_release_and_invalid_ring(self):
        full, _ = self.run_schedule(replace(self.policy, prefix=False))
        self.assertGreaterEqual(full.span("p0").start, full.span("a.head.2048").end)
        with self.assertRaisesRegex(ValueError, "63 ring"):
            early_issue(self.base, self.batches, replace(self.policy, slots=32))

    def test_sector_cuts_wait_for_last_byte_and_a_successful_poll(self):
        self.batches[0] = replace(self.batches[0], job_ends=(512, 1536, 2048))
        plan, _ = self.run_schedule(replace(self.policy, retry_us=50, gap_us=2))
        self.assertGreater(plan.span("a.sd.1536").start, plan.span("a.sd.512").end)
        self.assertGreaterEqual(plan.span("a.head.1536").start, plan.span("a.sd.1536").end)
        self.assertGreaterEqual(plan.span("p0").start, plan.span("a.head.1536").end)
        self.assertLess(plan.span("p0").start, plan.span("a.sd.2048").end)
        self.assertTrue(any("a.head.1536.empty." in s.name for s in plan.spans))

    def test_reject_bad_custom_cuts(self):
        for ends in ((1024,), (512, 512, 2048), (512, 2048), (513, 1536, 2048)):
            with self.subTest(ends=ends), self.assertRaisesRegex(ValueError, "descriptor cuts"):
                self.batches[0] = replace(self.batches[0], job_ends=ends)
                self.run_schedule(self.policy)

    def test_matched_nonoverlap_control(self):
        serial, _ = self.run_schedule(replace(self.policy, overlap=False))
        parallel, _ = self.run_schedule(self.policy)
        pi = [span for span in serial.spans if "pi" in span.resources]
        sd = [span for span in serial.spans if "sd" in span.resources]
        self.assertTrue(all(p.end <= s.start or s.end <= p.start for p in pi for s in sd))
        self.assertLess(parallel.makespan_ticks, serial.makespan_ticks)

    def test_cannot_reuse_slot_while_an_unread_job_is_still_running(self):
        trailing = StagedRead("a", 2048, (("p0", 1024),))
        with self.assertRaisesRegex(ValueError, "unread final descriptor"):
            early_issue(self.base, (trailing, self.batches[1]), replace(self.policy, slots=1))
