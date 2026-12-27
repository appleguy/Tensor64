"""Generic Tick scheduler regression tests (no private captures or SimPy needed)."""
import json
import unittest

from .resource_dag import (
    Poll, ScheduleError, Task, analyze_dependencies, chrome_trace, schedule_tasks,
)


class ResourceDagTests(unittest.TestCase):
    def test_service_uses_actual_issue_and_preserves_lower_bound(self):
        tasks = [Task("first",5,("pi",)),Task("next",7,("pi",)),
                 Task("reader",2,("cpu",),("next",))]
        limits = {"pi":1,"cpu":1}
        got = schedule_tasks(tasks, limits, issue_ticks=lambda t,at:t.ticks+(at if t.name=="next" else 0))
        self.assertEqual(got.span("next").start,5)
        self.assertEqual(got.resource_busy_ticks["pi"],17)
        self.assertEqual(got.makespan_ticks,19)
        self.assertEqual(got.dependency_lower_bound_ticks,9)
        with self.assertRaisesRegex(ScheduleError,"lower bound"):
            schedule_tasks(tasks,limits,issue_ticks=lambda t,at:1)

    def test_polls_can_starve_their_own_producer(self):
        polls = [Poll(name, 2, ("pi",), ("publish",), retry_ticks=1)
                 for name in ("first", "second")]
        with self.assertRaisesRegex(ScheduleError, "polling livelock.*publish"):
            schedule_tasks([*polls, Task("publish", 1, ("pi",))], {"pi": 1})
        # The same alternating polls are legal with an independent release.
        sd = Task("publish", 50, ("sd",), ready_tick=51)
        got = schedule_tasks([*polls, sd], {"pi": 1, "sd": 1})
        self.assertEqual(got.makespan_ticks, 106)

    def test_backward_chain_joins_a_later_release(self):
        chain = [Task(str(i), 1, ("cpu",), (str(i-1),) if i else ())
                 for i in reversed(range(3000))]
        tasks = [Task("join", 0, (), ("2999", "sd")),
                 Task("sd", 2, ("sd",), ready_tick=3001), *chain]
        by_name, end = analyze_dependencies(tasks, {"cpu": 1, "sd": 1})
        self.assertIs(by_name["join"], tasks[0])
        self.assertEqual((end["0"], end["2999"], end["join"]), (1, 3000, 3003))

    def test_failed_poll_frees_bus_and_success_waits_for_host(self):
        tasks = [Task("visible", 6, ("sd",)),
                 Poll("head", 2, ("cpu", "pi"), ("visible",), retry_ticks=3),
                 Task("body", 7, ("cpu",)), Task("read", 3, ("pi",), ("head",))]
        plan = schedule_tasks(tasks, {"sd": 1, "cpu": 1, "pi": 1})
        self.assertEqual(plan.span("head.empty.0").end, 2)
        self.assertEqual(plan.span("body").start, 2)
        self.assertEqual(plan.span("head").start, 9)
        self.assertEqual(plan.span("read").start, 11)
        self.assertEqual(plan.resource_busy_ticks["pi"], 7)
        self.assertEqual((plan.dependency_lower_bound_ticks, plan.makespan_ticks), (11, 14))

    def test_real_overlap_and_resource_locks(self):
        tasks = [
            Task("pack", 4, ("cpu",)),
            Task("rsp", 10, ("rsp",), ("pack",)),
            Task("macro", 6, ("cpu",), ("pack",)),
            Task("present", 2, ("dp",), ("rsp", "macro")),
        ]
        got = schedule_tasks(tasks, {"cpu": 1, "rsp": 1, "dp": 1})
        self.assertEqual([(s.start, s.end) for s in got.spans],
                         [(0, 4), (4, 14), (4, 10), (14, 16)])
        self.assertEqual(got.makespan_ticks, 16)
        self.assertEqual(got.dependency_lower_bound_ticks, 16)
        self.assertEqual(got.resource_busy_ticks, {"cpu": 10, "rsp": 10, "dp": 2})
        self.assertEqual(got.evidence, "SIM-UNVALIDATED")

    def test_fifo_competition_and_wait(self):
        got = schedule_tasks([Task("a", 6, ("cpu",)),
                              Task("b", 4, ("cpu",)),
                              Task("c", 3, ("rsp",))],
                             {"cpu": 1, "rsp": 1})
        self.assertEqual((got.span("b").start, got.span("b").wait_ticks), (6, 6))
        self.assertEqual(got.span("c").start, 0)
        self.assertEqual(got.makespan_ticks, 10)
        self.assertEqual(got.dependency_lower_bound_ticks, 6)
        self.assertEqual(got.resource_utilization["cpu"], 1.0)
        self.assertEqual(got.resource_utilization["rsp"], .3)

    def test_atomic_multiresource_no_hold_and_wait(self):
        tasks = [Task("rdram_rsp", 7, ("rsp", "rdram")),
                 Task("cart_dma", 5, ("cart", "rdram")),
                 Task("free_cpu", 4, ("cpu",)),
                 Task("dp", 3, ("dp",), ("rdram_rsp",))]
        got = schedule_tasks(tasks, {"rsp": 1, "rdram": 1,
                                     "cart": 1, "cpu": 1, "dp": 1})
        self.assertEqual(got.span("rdram_rsp").start, 0)
        self.assertEqual(got.span("cart_dma").start, 7)
        self.assertEqual(got.span("free_cpu").start, 0)
        self.assertEqual(got.span("dp").start, 7)
        self.assertEqual(got.makespan_ticks, 12)

    def test_capacity_two_and_explicit_release(self):
        got = schedule_tasks([
            Task("a", 6, ("sp_slot",)),
            Task("b", 6, ("sp_slot",)),
            Task("c", 3, ("sp_slot",), ready_tick=3),
            Task("d", 1, ("cpu",), ("a", "b"), ready_tick=2),
        ], {"sp_slot": 2, "cpu": 1})
        self.assertEqual((got.span("a").start, got.span("b").start), (0, 0))
        self.assertEqual(got.span("c").start, 6)
        self.assertEqual(got.span("d").start, 6)
        self.assertEqual(got.makespan_ticks, 9)
        self.assertAlmostEqual(got.resource_utilization["sp_slot"], 15/18)

    def test_zero_duration_fence_completes_before_issue(self):
        got = schedule_tasks([
            Task("dma_done", 5, ("dma",)),
            Task("fence", 0, (), ("dma_done",)),
            Task("consumer", 2, ("cpu",), ("fence",)),
            Task("later", 1, ("cpu",), ready_tick=7),
        ], {"dma": 1, "cpu": 1})
        self.assertEqual((got.span("fence").start, got.span("consumer").start),
                         (5, 5))
        self.assertEqual(got.span("later").start, 7)
        self.assertEqual(got.makespan_ticks, 8)

    def test_repeated_runs_are_deterministic(self):
        tasks = [Task(f"job{i}", 3, ("cpu",)) for i in range(10)]
        a = schedule_tasks(tasks, {"cpu": 1})
        b = schedule_tasks(tasks, {"cpu": 1})
        self.assertEqual(a, b)
        self.assertEqual(a.makespan_ticks, 30)
        self.assertEqual([s.start for s in a.spans], list(range(0, 30, 3)))

    def test_fence_unlocks_earlier_declaration_on_following_pass(self):
        result = schedule_tasks([
            Task("early", 1, ("pi",), ("fence",)),
            Task("fence", 0, (), ("ready",)),
            Task("later", 3, ("pi",), ("ready",)),
            Task("ready", 2, ("cpu",)),
            Task("after", 1, ("cpu",), ("early",), ready_tick=8),
        ], {"pi": 1, "cpu": 1})
        self.assertEqual([s.start for s in result.spans], [5, 2, 2, 0, 8])
        self.assertEqual(result.span("early").wait_ticks, 3)

    def test_chrome_export_labels_every_span_sim_only(self):
        schedule = schedule_tasks([
            Task("cpu", 7, ("cpu",)),
            Task("rsp", 4, ("rsp",), ("cpu",)),
        ], {"cpu": 1, "rsp": 1})
        trace = chrome_trace(schedule, ticks_per_second=10)
        json.dumps(trace)
        rows = [row for row in trace["traceEvents"] if row["ph"] == "X"]
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["dur"], 700_000)
        self.assertEqual(rows[1]["ts"], 700_000)
        self.assertEqual({row["args"]["evidence"] for row in rows},
                         {"SIM-UNVALIDATED"})
        self.assertNotIn("MEASURED-PHYS", json.dumps(trace))

    def test_invalid_tasks_rejected(self):
        valid = {"cpu": 1}
        for tasks, cap in [
            ([Task("a", 3, ("unknown",))], valid),
            ([Task("a", 3, ("cpu",)), Task("a", 1)], valid),
            ([Task("a", -1)], valid),
            ([Task("a", True)], valid),
            ([Task("a", 2, ("cpu", "cpu"))], valid),
            ([Task("a", 2, depends_on=("missing",))], valid),
            ([Task("a", 2, depends_on=("b",)),
              Task("b", 2, depends_on=("a",))], valid),
            ([Task("a", 1, ready_tick=-1)], valid),
            ([Task("a", 1)], {"cpu": 0}),
            ([Task("a", 1)], {"cpu": True}),
        ]:
            with self.subTest(tasks=tasks, capacities=cap):
                with self.assertRaises(ScheduleError):
                    schedule_tasks(tasks, cap)

    def test_empty_tasks(self):
        s = schedule_tasks([], {"cpu": 1})
        self.assertEqual(s.makespan_ticks, 0)
        self.assertEqual(s.resource_utilization["cpu"], 0.0)


if __name__ == "__main__":
    unittest.main()
