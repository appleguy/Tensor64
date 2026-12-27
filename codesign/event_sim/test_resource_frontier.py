"""Differential tests against the existing scheduler, including same-tick fences."""
import random
import unittest

from .resource_dag import Poll, schedule_tasks, Task, ScheduleError
from .resource_frontier import schedule_frontier, critical_chain


class FrontierTests(unittest.TestCase):
    def test_early_status_reads_occupy_host_and_pi(self):
        tasks = [Task("visible", 6, ("sd",)),
                 Poll("head", 2, ("cpu", "pi"), ("visible",), retry_ticks=3),
                 Task("body", 7, ("cpu",)), Task("read", 3, ("pi",), ("head",))]
        cap = {"sd": 1, "cpu": 1, "pi": 1}
        got = schedule_frontier(tasks, cap)
        self.assertEqual(got.makespan_ticks, 14)
        self.assertEqual(got.span("head.empty.0").end, 2)
        self.assertEqual(got, schedule_tasks(tasks, cap))

    def test_equivalence(self):
        rng = random.Random(0x6435)
        for _ in range(300):
            cap = {"cpu": 1, "sp": 1, "ring": rng.randint(1, 3)}
            tasks = []
            for i in range(rng.randrange(36)):
                deps = tuple(str(j) for j in rng.sample(range(i), rng.randint(0, min(i, 4))))
                tasks.append(Task(str(i), rng.choice([0, 0, 1, 3, 10]),
                                  tuple(rng.sample(list(cap), rng.randrange(4))),
                                  deps, rng.randrange(9)))
            rng.shuffle(tasks)
            self.assertEqual(schedule_frontier(tasks, cap), schedule_tasks(tasks, cap))

    def test_chain(self):
        s = schedule_frontier([Task("fit", 5, ("cpu",)), Task("dma", 2, ("pi",)),
                               Task("launch", 1, ("cpu",), ("dma",)),
                               Task("done", 7, ("pi",), ("launch",))], {"cpu": 1, "pi": 1})
        self.assertEqual([x.name for x in critical_chain(s)], ["fit", "launch", "done"])
        with self.assertRaises(ValueError):
            critical_chain(schedule_frontier([], {"queue": 2}))

    def test_invalid(self):
        with self.assertRaises(ScheduleError):
            schedule_frontier([Task("cycle", 0, (), ("cycle",))], {})
        with self.assertRaises(ScheduleError):
            schedule_frontier([Task("unpriced", -1)], {})
