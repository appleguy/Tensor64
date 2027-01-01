import unittest

import plan
from test_whole_reply import MACHINE, dense, experts
from window import both, check, free, listed, stretch


def built(work, cpu_us=0., **more):
    price = dict(source="t", sd_clock_mhz=100, pi=dict(default=dict(rate_MBps=50., fixed_us=20., handover_us=0., irq_us=None, cpu_us=cpu_us)),
                 sd=dict(default=dict(rate_MBps=40., fixed_us=300., jump_us=100., cpu_us=cpu_us)))
    return stretch(plan, dict(work, build="t"), {**MACHINE, "build_prices": dict(t=price)}, 2, 2, 1, 0, None, **more)


def card(work):
    for stage in work["stages"]:
        for block in stage["blocks"]:
            block["home"] = "card"
    return work


class Window(unittest.TestCase):
    def test_jobs_follow_the_description(self):
        jobs = built(card(dense(2)), cpu_us=5.)
        self.assertEqual(sum(job["lanes"] == ("PI",) for job in jobs.values()), 8)
        self.assertEqual(sum(job["ns"] for name, job in jobs.items() if " ask " in name), 5000*(8 + 8))
        # The second layer's own work waits for everything in the first.
        self.assertEqual(len(jobs["1 cpu"]["after"]), 4)

    def test_a_block_is_read_from_where_it_lives(self):
        work = dense(1)
        card, cart, ram, _ = work["stages"][0]["blocks"]
        card["home"], ram["home"] = "card", "ram"
        jobs = built(work)
        count = lambda lane: sum(job["lanes"] == (lane,) for job in jobs.values())
        self.assertEqual((count("SD"), count("PI"), count("RSP")), (1, 3, 4))

    def test_one_thread_waits_for_each_transfer(self):
        """Transfer b+1 is asked for once launch b has begun, and the work on b's results waits for it to land."""
        work = card(dense(1))
        for k, block in enumerate(work["stages"][0]["blocks"]):
            block["name"] = f"w {k}"
        jobs = built(work, cpu_us=5., one_thread=True)
        ask, cpu = jobs["0.1.0 ask bus"], jobs["0.0.0 cpu"]
        self.assertIn("0.0.0 bus", ask["after"])
        self.assertNotIn("0.0.0 rsp", ask["after"])
        self.assertIn("0.1.0 bus", cpu["after"])
        room = 2*max(job.get("space", 0) for job in jobs.values())
        self.assertEqual(check(jobs, listed(jobs, 1, room), 1, room), [])

    def test_free_order_is_safe_and_never_longer(self):
        jobs = built(experts(3), picks=[{str(k): [0, 1] for k in range(3)}]*3)
        room = 2*max(job.get("space", 0) for job in jobs.values())
        found = both(jobs, 2, room, seconds=10)
        self.assertLessEqual(found["free_ms"], found["listed_ms"])
        self.assertLessEqual(found["bound_ms"], found["free_ms"] + 1e-6)
        self.assertGreaterEqual(found["bound_ms"], max(found["busy_ms"].values()) - 1e-6)

    def test_a_better_order_is_found(self):
        # The first read is a long one that is used last: reading it second lets the work begin earlier.
        job = lambda rank, lane, ns, after=(), **more: dict(lanes=(lane,), ns=ns, after=list(after), rank=rank, **more)
        jobs = dict(big=job(0, "SD", 100, until=["move big"]), small=job(1, "SD", 10, until=["move small"]))
        jobs["move big"] = job(2, "PI", 10, ["big"], space=1, until="run big")
        jobs["move small"] = job(3, "PI", 10, ["small"], space=1, until="run small")
        jobs["run big"] = job(4, "RSP", 10, ["move big"])
        jobs["run small"] = job(5, "RSP", 200, ["move small"])
        first = listed(jobs, 2, 2)
        best, low, proven = free(jobs, 2, 2, first)
        self.assertTrue(proven)
        self.assertEqual(max(best[n] + job["ns"] for n, job in jobs.items()), low)
        self.assertLess(low, max(first[n] + job["ns"] for n, job in jobs.items()))

    def test_check_sees_what_is_broken(self):
        jobs = built(card(dense(1)))
        room = max(job.get("space", 0) for job in jobs.values())
        good = listed(jobs, 1, room)
        self.assertEqual(check(jobs, good, 1, room), [])
        name = next(n for n, job in jobs.items() if job["lanes"] == ("RSP",))
        self.assertTrue(check(jobs, {**good, name: 0}, 1, room))
        self.assertTrue(any("page" in line for line in check(jobs, listed(jobs, 4, room), 1, room)))


if __name__ == "__main__":
    unittest.main()
