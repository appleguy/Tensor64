import random
import unittest

from link import freed, length, linked
from test_whole_reply import experts
from test_window import built
from window import ahead, both, check, floor, listed


class Link(unittest.TestCase):
    def test_a_stretch_of_everything_is_the_whole_solve(self):
        job = lambda rank, lane, ns, after=(), **more: dict(lanes=(lane,), ns=ns, after=list(after), rank=rank, **more)
        jobs = dict(big=job(0, "SD", 100, until=["move big"]), small=job(1, "SD", 10, until=["move small"]))
        jobs["move big"] = job(2, "PI", 10, ["big"], space=1, until="run big")
        jobs["move small"] = job(3, "PI", 10, ["small"], space=1, until="run small")
        jobs["run big"] = job(4, "RSP", 10, ["move big"])
        jobs["run small"] = job(5, "RSP", 100, ["move small"])
        start = listed(jobs, 2, 2)
        new, gain, most, proven = freed(jobs, start, 2, 2, 0, 10**6, seconds=10)
        self.assertTrue(proven)
        self.assertEqual(check(jobs, new, 2, 2), [])
        self.assertEqual(length(jobs, new), 130)
        self.assertEqual(length(jobs, start) - gain, 130)

    def test_every_stretch_gives_a_legal_plan_that_is_never_longer(self):
        rng = random.Random(5)
        for seed in range(6):
            jobs = built(experts(4), picks=[{str(k): [0, 1] for k in range(4)}]*3, join_us=10. if seed % 2 else None)
            room = 2*max(job.get("space", 0) for job in jobs.values())
            start = listed(jobs, 2, room)
            end = length(jobs, start)
            lo = rng.randrange(end // 2)
            new, gain, most, _ = freed(jobs, start, 2, room, lo, lo + rng.randrange(1, end // 2), seconds=5)
            self.assertEqual(check(jobs, new, 2, room), [])
            self.assertEqual(length(jobs, new), end - gain)
            self.assertLessEqual(gain, most)

    def test_linked_stretches_reach_what_one_whole_solve_proves(self):
        jobs = built(experts(3), picks=[{str(k): [0, 1] for k in range(3)}]*3)
        room = 2*max(job.get("space", 0) for job in jobs.values())
        best = both(jobs, 2, room, seconds=20)
        found = linked(jobs, listed(jobs, 2, room), 2, room, size=20, seconds=5)
        self.assertEqual(check(found["jobs"], found["starts"], 2, room), [])
        self.assertTrue(found["settled"])
        self.assertLessEqual(found["ms"], found["was_ms"])
        self.assertGreaterEqual(found["ms"] + 1e-6, best["bound_ms"])
        self.assertLessEqual(found["ms"], best["free_ms"] * 1.03)

    def test_times_beside_transfers_hold_after_a_change(self):
        from window import beside, settled
        jobs = built(experts(3), picks=[{str(k): [0, 1] for k in range(3)}]*3)
        for job in jobs.values():
            if job["lanes"] == ("CPU",) and job["ns"]:
                job["beside"] = job["ns"] // 5
        room = 2*max(job.get("space", 0) for job in jobs.values())
        jobs, start = settled(ahead, jobs, 2, room)
        found = linked(jobs, start, 2, room, size=20, seconds=5)
        need = beside(found["jobs"], found["starts"])[0]
        self.assertTrue(all(found["jobs"][n]["ns"] >= ns for n, ns in need.items()))
        self.assertGreaterEqual(found["ms"] * 1e6 + 1, floor(jobs) * .8)


if __name__ == "__main__":
    unittest.main()
