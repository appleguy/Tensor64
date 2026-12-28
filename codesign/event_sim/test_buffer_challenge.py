"""Tiny adversarial FIFO programs. All comparisons use exact integer ticks.

Shared menu decisions must be legal separately on each timing order. The
oracle can choose a different trace for each known set of durations. A
positive gap to its offline minimum alone does not identify an online win.
"""
from dataclasses import replace
from random import Random
import unittest

from . import v8_native_search as search
from .buffer_planning import Budget
from .test_buffer_oracle import Job, oracle
from .v8_native_buffers import Call


def program(orders, fee, dims=(2,2)):
    """Bind costs and traffic without reading any physical model or trace."""
    calls, clocks = [], {}
    for i, versions in enumerate(zip(*orders, strict=True)):
        j = versions[0]
        n = len(j.rows)
        work = sum(j.rows)
        assert all(v.sd_tail == orders[0][0].sd_tail and v.rows == j.rows for v in versions)
        assert all(sum(j.rows[:k]) == k*work//n for k in range(n))
        sizes = tuple((v.submit, v.sd_service+v.sd_tail, v.pi_setup+v.wire+v.restore, v.wire)
                      for v in versions)
        calls.append(Call(i, 10*i, i+1, n, work*2, "within" if i else None, sizes))
        clocks[i+1] = [dict(charges=dict(fast=dict(publish_cache=0, fast_arm=0, pi_issue=v.pi_setup,
                         pi_wait=v.wire, fast_restore=v.restore, tag_release=0))) for v in versions]
    source = search.Reader({"p":calls}, clocks, {}, {}, (0,)*len(orders), 0, 0, {})
    budget = Budget(tuple(i*search.PAGE_B for i in range(dims[0])), tuple(i*4096 for i in range(dims[1])),
                    search.PAGE_B, 4096, "tiny")
    variant = search.Variant("within", policy=search.Policy(check=fee, reserve=orders[0][0].sd_tail))
    return search.compile_program(source, budget, variant)


def examples(count=12):
    rng = Random(371)
    for _ in range(count):
        fee = rng.randrange(1,4)
        tail = rng.randrange(0,3)
        jobs = []
        for i in range(rng.randint(2,4)):
            n, amount = rng.randint(1,4), rng.randint(3,23)
            rows = tuple((k+1)*amount//n-k*amount//n for k in range(n))
            jobs.append(Job(rng.randrange(4),rng.randint(1,12),tail,rng.randrange(4),
                            rng.randint(1,12),rng.randrange(3),rows))
        yield tuple(jobs), fee


def retry_jobs():
    prefix = Job(1,4,1,1,1,1,(4,4))
    return tuple((prefix,Job(1,sd,1,1,8,1,(4,4))) for sd in (5,4))


def carry_jobs():
    # At retirement of job 0 the current PI belongs to 2. Job 1 is ready.
    return tuple(Job(1,5,1,1,wire,1,rows) for wire,rows in
                 ((5,(7,7)), (5,(12,)), (5,(1,)), (10,(1,))))


def observed(p, plan, order):
    trace = []
    machine = search.PlannedChain(p.reader.parts["p"], p.reader.clocks, {}, order,
                                  p.variant.policy, plan, trace=trace)
    stats = machine.run()
    return machine.now, stats, trace


def heterogeneous():
    # Fixed reduction of seed 371 program 5. A small middle transfer
    # changes whether a three-tick entry status probe is useful.
    jobs = (Job(2,4,1,1,12,1,(2,2,3)), Job(2,11,1,1,4,2,(6,6,7)),
            Job(1,7,1,1,1,2,(5,5,5)), Job(2,2,1,0,9,2,(4,5,4,5)))
    # Distinct opposite-order transfer durations, same row partitions.
    other = tuple(j._replace(wire=j.wire+1) for j in jobs)
    return (jobs,other), 3


def challenge():
    """Yield (fixture index, carts, landings, fee, offline optimum, actual, plan)."""
    for index, (jobs,fee) in enumerate(examples()):
        p = program((jobs,),fee)
        results = search.search(p,exhaustive=True)["allocations"]
        for c,l in p.budget.dimensions(len(jobs)):
            row = results[f"{c}x{l}"]
            yield index, c, l, fee, oracle(jobs,c,l,fee)[0], row["partial"], row["plan"]


class BufferChallenge(unittest.TestCase):
    def verify_trace(self, jobs, plan, fee, observed_run):
        """Check charged observations by program order and both leases by timestamps."""
        wall, stats, trace = observed_run
        fronts = {}
        pending = {"sd":None, "pi":None}
        consumer = checks = clock = row_work = 0
        in_math = False
        for t,event,i,*extra in trace:
            # Independently account for every foreground tick. The only gaps
            # allowed between controls are runs of whole rows, or a blocking
            # join for the actual demand. Synthetic costs have no contention.
            j = jobs[i]
            if event in ("sd_issue", "pi_issue"):
                duration = j.submit if event == "sd_issue" else j.pi_setup
            elif event in ("sd_confirm", "pi_join_restore", "sd_busy", "pi_busy"):
                bus = event[:2]
                deadline = fronts[bus+"_issue",i][0] + (j.sd_service if bus == "sd" else j.wire)
                busy = event.endswith("busy")
                tail = 0 if busy else (j.sd_tail if bus == "sd" else j.restore)
                self.assertEqual(t-tail < deadline, busy)
                duration = (fee if i != consumer else max(0,deadline-clock)) + tail
            elif event in ("pi_source", "pi_idle"):
                fronts[event,i] = (t,extra)
                continue  # annotations within a command
            else:
                duration = 0
            gap = t-duration-clock
            self.assertGreaterEqual(gap,0)
            if gap:
                self.assertTrue(in_math)
                row_work += gap
                chunks = jobs[consumer].rows
                self.assertIn(row_work, [sum(chunks[:k+1]) for k in range(len(chunks))])
            clock = t
            if event == "consume_begin":
                self.assertFalse(in_math)
                self.assertEqual(i,consumer)
                in_math = True
            if event in ("sd_issue", "pi_issue"):
                bus = event[:2]
                self.assertIsNone(pending[bus])
                pending[bus] = i
            if event.startswith("sd_"):
                self.assertIsNone(pending["pi"])
            if event in ("sd_busy", "pi_busy", "pi_join_restore", "sd_confirm"):
                bus = event[:2]
                self.assertEqual(pending[bus], i)
                self.assertGreaterEqual(i, consumer)
                if event.endswith("busy"):
                    checks += 1
                    continue
                # A lookahead grant is paid even after a different job retired.
                checks += int(i != consumer)
                pending[bus] = None
            if event == "consume_end":
                self.assertEqual(i, consumer)
                self.assertEqual(row_work, sum(j.rows))
                row_work = 0
                in_math = False
                consumer += 1
            fronts[event,i] = (t,extra)
        self.assertEqual(consumer, len(jobs))
        self.assertEqual(stats["sd_sectors"], stats["pi_sectors"])
        self.assertEqual(stats["sd_sectors"], len(jobs)*(len(jobs)+1)//2)
        self.assertEqual(stats["checks"], checks*fee)
        self.assertEqual(pending, {"sd":None,"pi":None})
        self.assertEqual(wall, fronts["consume_end",len(jobs)-1][0])
        free = {}
        for i,j in enumerate(jobs):
            def when(event):
                return fronts[event,i][0]
            for pool,cap,release in (("cart",plan.cart,"cart_release"),
                                     ("ram",plan.ram,"consume_end")):
                start, (slot,) = fronts[pool+"_acquire",i]
                self.assertTrue(0 <= slot < cap)
                self.assertGreaterEqual(start, free.get((pool,slot),0))
                free[pool,slot] = when(release)
            self.assertEqual(when("cart_acquire")+j.submit, when("sd_issue"))
            self.assertLessEqual(when("sd_issue")+j.sd_service+j.sd_tail, when("sd_confirm"))
            self.assertLessEqual(when("sd_confirm"), when("ram_acquire"))
            self.assertEqual(when("ram_acquire")+j.pi_setup, when("pi_issue"))
            self.assertLessEqual(when("pi_issue")+j.wire, when("pi_idle"))
            self.assertEqual(when("pi_idle")+j.restore, when("cart_release"))
            self.assertEqual(when("cart_release"), when("pi_join_restore"))
            self.assertLessEqual(when("pi_join_restore"), when("consume_begin"))
            self.assertLessEqual(when("consume_begin")+sum(j.rows), when("consume_end"))

    def test_paid_retry_without_foreknowledge(self):
        orders = retry_jobs()
        p = program(orders,1)
        optimum = [oracle(jobs,2,2,1)[0] for jobs in orders]
        self.assertEqual(optimum, [31,30])
        # Same policy for both orders. It never reads the completion timestamp.
        fixed = search.Plan(2,2,0,True,burst=2)
        self.assertIn(replace(fixed,cart=1), tuple(search.schedules(p,exhaustive=True)))
        for i,jobs in enumerate(orders):
            result = observed(p,fixed,i)
            self.verify_trace(jobs,fixed,1,result)
            self.assertEqual(result[0], optimum[i])
            self.assertEqual(sum(e[1]=="sd_busy" for e in result[2]), 1-i)
        record = search.search(p,exhaustive=True)
        self.assertEqual(record["best"]["partial"], sum(optimum)/2)

    def test_paid_future_pi_join_and_two_lifetimes(self):
        jobs = carry_jobs()
        p = program((jobs,),1,(3,3))
        optimum, _ = oracle(jobs,2,3,1)
        self.assertEqual(optimum,59)
        plan = search.Plan(2,3,1,True)
        result = observed(p,plan,0)
        self.verify_trace(jobs,plan,1,result)
        self.assertEqual(result[0], optimum)
        self.assertEqual(result[1]["rdram_peak"],3)

    def test_equivalent_larger_cart_keeps_cheaper_plan(self):
        jobs = carry_jobs()
        p = program((jobs,),1,(3,3))
        winners = search.search(p,exhaustive=True)["allocations"]
        control = search.Plan(3,1,0,False)
        self.assertEqual(search.replay(p,control)[0]["partial"],74)
        self.assertEqual(winners["3x1"]["partial"],74)
        for c,l in p.budget.dimensions(len(jobs)):
            winner = winners[f"{c}x{l}"]
            plan = search.Plan(**winner["plan"])
            self.assertEqual((plan.cart,plan.ram),(c,l))
            self.assertEqual(search.replay(p,plan)[0]["partial"], winner["partial"])
            self.assertGreaterEqual(winner["partial"], oracle(jobs,c,l,1)[0])

    def test_fixed_seed_and_independent_minima(self):
        fixtures = list(examples())
        for i,c,l,fee,floor,ticks,spec in challenge():
            with self.subTest(index=i,cart=c,ram=l):
                self.assertGreaterEqual(ticks, floor)
                jobs = fixtures[i][0]
                plan = search.Plan(**spec)
                run = observed(program((jobs,),fee),plan,0)
                self.verify_trace(jobs,plan,fee,run)
                self.assertEqual(ticks,run[0])

    def test_all_menus_on_three_landings(self):
        jobs = carry_jobs()
        p = program((jobs,),1,(2,3))
        floors = {k:oracle(jobs,*k,1)[0] for k in p.budget.dimensions(len(jobs))}
        for base in search.schedules(p,exhaustive=True):
            for c in (1,2):
                plan = replace(base,cart=c)
                run = observed(p,plan,0)
                self.assertGreaterEqual(run[0], floors[c,plan.ram], plan)
                self.verify_trace(jobs,plan,1,run)

    def test_heterogeneous_entry_decisions(self):
        orders, fee = heterogeneous()
        p = program(orders,fee)
        plan = search.Plan(2,2,0,True,skip_short=True)
        for i,jobs in enumerate(orders):
            floor = oracle(jobs,2,2,fee)[0]
            variant = observed(p,plan,i)
            self.verify_trace(jobs,plan,fee,variant)
            self.assertEqual(variant[0], floor)
            self.assertEqual(floor, (103,105)[i])
        best = search.search(p,exhaustive=True)["best"]["partial"]
        self.assertEqual(best,104)

    def test_two_order_predictors_pay_for_observations(self):
        orders, fee = heterogeneous()
        p = program(orders,fee)
        plans = tuple(search.schedules(p,exhaustive=True))
        self.assertTrue(any(plan.period == search.PREDICT for plan in plans))
        for i,jobs in enumerate(orders):
            floors = {k:oracle(jobs,*k,fee)[0] for k in p.budget.dimensions(len(jobs))}
            for base in plans:
                for c in (1,2):
                    plan = replace(base,cart=c)
                    run = observed(p,plan,i)
                    self.assertGreaterEqual(run[0],floors[c,plan.ram],plan)
                    self.verify_trace(jobs,plan,fee,run)


if __name__ == "__main__":
    unittest.main()


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.371
