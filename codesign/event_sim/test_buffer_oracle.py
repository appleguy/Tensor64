"""Independent shortest schedules for tiny FIFO SD -> PI -> CPU chains.

One slot holds one whole job. All addresses are already known. There is
no retained-sector work, PI slowdown, or SD blockage while PI is active.
Rows are indivisible CPU chunks, including a possible last partial chunk.
Only demanding the current head permits a blocking join. Otherwise the
foreground can skip a poll, pay a status check, or repeat paid polling at
the checkpoint. No completion is visible without a successful observation.

This is a deterministic offline lower envelope for that action set. The
witness is a trace for fixed durations, not an online dispatch policy.
Only the comparison adapter imports production code.
"""
from heapq import heappop, heappush
from typing import NamedTuple
import unittest


class Job(NamedTuple):
    submit: int
    sd_service: int  # autonomous part only
    sd_tail: int     # successful status + retirement, once
    pi_setup: int    # cache publication, profile and LEN
    wire: int
    restore: int     # includes release
    rows: tuple


class Step(NamedTuple):
    action: str
    job: int
    start: int
    end: int


class _State(NamedTuple):
    submitted: int = 0
    launched: int = 0
    consumed: int = 0
    row: int = 0
    sd: int = -1
    pi: int = -1

    def advance(self, ticks):
        # -1 means observed and released. 0 still owns its transfer slot.
        def age(left):
            return -1 if left == -1 else max(0, left-ticks)
        return self._replace(sd=age(self.sd), pi=age(self.pi))


def _moves(jobs, carts, landings, check, state):
    """FIFO fronts determine all held leases, independent of ring labels."""
    s, p, c, row, sd, pi = state
    confirmed = s - int(sd >= 0)
    restored = p - int(pi >= 0)
    # [restored, s) owns cart pages, [c, p) owns RDRAM landings.
    if c < restored:
        chunks = jobs[c].rows
        dt = chunks[row]
        last = row+1 == len(chunks)
        yield "row", c, dt, state.advance(dt)._replace(consumed=c+int(last), row=0 if last else row+1)

    if pi < 0:
        if sd < 0 and s < len(jobs) and s-restored < carts:
            j = jobs[s]
            yield "sd_issue", s, j.submit, state._replace(submitted=s+1, sd=j.sd_service)
        if p < confirmed and p-c < landings:
            j = jobs[p]
            yield "pi_issue", p, j.pi_setup, state.advance(j.pi_setup)._replace(launched=p+1, pi=j.wire)

    # No SD register access in a PI window, even after the wire has stopped.
    if pi >= 0:
        kind, i, left, tail = "pi", p-1, pi, jobs[p-1].restore
    elif sd >= 0:
        kind, i, left, tail = "sd", s-1, sd, jobs[s-1].sd_tail
    else:
        return
    if i == c:
        action, dt = "demand", left+tail
    elif left <= check:
        action, dt = "check", check+tail
    else:
        # A zero-cost busy sample leaves the identical state and is dominated.
        if check:
            yield kind+"_busy", i, check, state.advance(check)
        return
    yield kind+"_"+action, i, dt, state.advance(dt)._replace(**{kind:-1})


def oracle(jobs, carts, landings, check):
    """Return (earliest wall, chronological witness). Costs are integer ticks."""
    jobs = tuple(jobs)
    if (carts < 1 or landings < 1 or check < 0 or
            any(not j.rows or min(*j[:-1], *j.rows) < 0 for j in jobs)):
        raise ValueError("positive capacities and nonnegative times required")
    start = _State()
    best, via, queue = {start:0}, {}, [(0, start)]
    while queue:
        wall, state = heappop(queue)
        if wall != best[state]:
            continue
        if state.consumed == len(jobs):
            path = []
            while state != start:
                state, step = via[state]
                path.append(step)
            return wall, tuple(reversed(path))
        for action, i, dt, after in _moves(jobs, carts, landings, check, state):
            finish = wall+dt
            # Identical FIFO fronts, checkpoint and residuals have identical
            # suffixes. Earlier arrival dominates without a beam or horizon.
            if after not in best or finish < best[after]:
                best[after] = finish
                via[after] = state, Step(action, i, wall, finish)
                heappush(queue, (finish, after))
    raise AssertionError("no serial schedule")


def chain(jobs, carts, check, *, entry=False, burst=1, row_checks=True):
    """Run Chain directly or try a causal checkpoint variant for a witness."""
    from .v8_native_buffers import Call
    from .v8_native_rdram import Chain, Policy

    class Probe(Chain):
        def demand(self, i):
            super().demand(i)
            if entry and self.sd is not None:
                self.progress()

        def progress(self):
            # Retry only the same outstanding command. Never read the
            # completion time to decide on an action.
            pending = self.sd
            for _ in range(burst):
                super().progress()
                if self.pi is not None or self.sd is None or self.sd is not pending:
                    return

    calls, charges, trace = [], {}, []
    for i, j in enumerate(jobs):
        work, rows = sum(j.rows), len(j.rows)
        if (j.sd_tail != jobs[0].sd_tail or
                any(work*k//rows != sum(j.rows[:k]) for k in range(1, rows))):
            raise ValueError("Chain requires a common SD reserve and proportional row times")
        key = i+1  # synthetic lookup label, not a trace sector count
        costs = (j.submit, j.sd_service+j.sd_tail, j.pi_setup+j.wire+j.restore, j.wire)
        calls.append(Call(i, 0, key, rows, 2*work, "within", (costs,)))
        charges[key] = [{"charges":{"fast":dict(publish_cache=0, fast_arm=0, pi_issue=j.pi_setup,
                                                pi_wait=j.wire, fast_restore=j.restore, tag_release=0)}}]
    interval = 1 if row_checks else max(c.rows for c in calls)
    policy = Policy(rows=interval, check=check, reserve=jobs[0].sd_tail)
    cls = Probe if entry or burst != 1 else Chain
    runner = cls(calls, charges, {}, carts, 0, policy, trace)
    runner.run()
    return runner.now, trace


def fixtures():
    """Return (job sequence, fee) for the independent audit."""
    paid = (Job(1,8,1,1,8,1,(4,4)),)*3
    # .311 FAST 25 sectors, rep 0. Chain's default 256-tick reserve is
    # deducted from SD wait, not added. CPU checkpoint times are synthetic.
    def mixed(chunk):
        return (Job(227+7370+265,53913-256,256,6348+1290+114,11801,
                    1163+162,(chunk,chunk)),)*2, 256

    return {
        "balanced": ((Job(0,8,0,0,8,0,(4,4)),)*3, 0),
        "positive": (paid, 1),
        "expensive": (paid, 9),
        "cpu": ((Job(0,2,0,0,2,0,(10,10)),)*3, 0),
        "sd": ((Job(0,12,0,0,3,0,(1,1)),)*3, 0),
        "pi": ((Job(0,3,0,0,12,0,(1,1)),)*3, 0),
        "poll": ((Job(1,33,1,1,4,1,(2,2,2,2)),)*3, 7),
        "fees25_short": mixed(16000),
        "fees25_edge": mixed(32000),
        "fees25_long": mixed(40000),
    }


def comparison(jobs, check):
    return tuple(oracle(jobs,c,l,check)[0] for c,l in ((1,1),(1,2),(2,1),(2,2))) + (
        chain(jobs,1,check)[0], chain(jobs,2,check)[0])


class BufferOracleTests(unittest.TestCase):
    def test_both_resources_needed(self):
        # Cold latency + 3 consumers = 40. With one page, all SD/PI work
        # serializes before last math. With one landing, PI/math serialize.
        for name, costs in (("balanced",(56,56,56,40)), ("positive",(68,68,68,54))):
            jobs, check = fixtures()[name]
            self.assertEqual(comparison(jobs,check)[:4], costs)
            # Check SD immediately after the demanded PI restores. Skip
            # mid-consumer PI probes, even when their cost would be zero.
            self.assertEqual(chain(jobs,2,check,entry=True,row_checks=False)[0], costs[-1])

    def test_separate_saturation_bounds(self):
        # CPU: initial read then all math. SD: all reads then final PI and
        # math. PI: first read, all PI and final math. Each is achieved.
        for name, costs in (("cpu",(68,64,68,4+3*20)), ("sd",(47,47,41,3*12+3+2)),
                            ("pi",(47,47,45,3+3*12+2))):
            self.assertEqual(comparison(*fixtures()[name])[:4], costs)

    def test_skip_poll(self):
        jobs, fee = fixtures()["expensive"]
        self.assertEqual(comparison(jobs,fee)[:4], (68,68,68,68))
        self.assertEqual(chain(jobs,2,fee,row_checks=False)[0], 68)

    def test_calibrated_command_costs(self):
        for length, costs in (("short",(197306,197306,176428,176428)),
                              ("edge",(239649,239649,239649,228872)),
                              ("long",(271649,271649,271649,260104))):
            jobs, check = fixtures()["fees25_"+length]
            self.assertEqual(comparison(jobs,check)[:4], costs)
            self.assertEqual(oracle(jobs[:1],1,1,check)[0], 82653+sum(jobs[0].rows))
        jobs, check = fixtures()["fees25_edge"]
        wall, events = chain(jobs,2,check,burst=4)
        self.assertEqual(wall, 228872)
        self.assertEqual([t for t,action,_ in events if action=="sd_busy"],
                         [122771,123027,123283])
        self.assertIn([123795,"sd_confirm",1], events)

    def test_chain_is_feasible_not_a_lower_bound(self):
        for name, (jobs, check) in fixtures().items():
            with self.subTest(name=name):
                _, single, _, dual, c1, c2 = comparison(jobs,check)
                self.assertGreaterEqual(c1, single)
                self.assertGreaterEqual(c2, dual)

    def test_witness_leases_and_release(self):
        for jobs, check in fixtures().values():
            wall, witness = oracle(jobs,2,2,check)
            now, active, ready, cart, ram = 0, {}, set(), set(), set()
            rows = [0]*len(jobs)
            for action, i, begin, end in witness:
                self.assertEqual(begin, now)
                now = end
                j = jobs[i]
                if action == "row":
                    self.assertIn(i, ram)
                    self.assertNotIn(i, cart)
                    self.assertEqual(end-begin, j.rows[rows[i]])
                    rows[i] += 1
                    if rows[i] == len(j.rows):
                        ram.remove(i)
                    continue
                bus, verb = action.split("_")
                if bus == "sd":
                    self.assertNotIn("pi", active)
                if verb == "issue":
                    self.assertNotIn(bus, active)
                    if bus == "sd":
                        self.assertEqual(end-begin, j.submit)
                        self.assertLess(len(cart), 2)
                        cart.add(i)
                        active[bus] = (i,end+j.sd_service,j.sd_tail)
                    else:
                        self.assertEqual(end-begin, j.pi_setup)
                        self.assertLess(len(ram), 2)
                        ready.remove(i)
                        ram.add(i)
                        active[bus] = (i,end+j.wire,j.restore)
                    continue
                owner, done, release = active[bus]
                self.assertEqual(owner, i)
                if verb == "busy":
                    self.assertEqual(end-begin, check)
                    self.assertLess(end, done)
                    continue
                if verb == "demand":
                    self.assertEqual(end, max(begin,done)+release)
                else:
                    self.assertEqual(end, begin+check+release)
                    self.assertGreaterEqual(begin+check, done)
                del active[bus]
                if bus == "sd":
                    ready.add(i)
                else:
                    cart.remove(i)
            self.assertEqual(rows, [len(j.rows) for j in jobs])
            self.assertEqual(now, wall)
            self.assertFalse(active or ready or cart or ram)

    def test_no_lookahead(self):
        job = Job(2,3,1,4,5,6,(7,8))
        self.assertEqual(oracle((),1,1,1), (0,()))
        self.assertEqual(oracle([job],2,2,7)[0], 36)
        self.assertEqual(chain([job],2,7)[0], 36)
        with self.assertRaises(ValueError):
            oracle([job],0,1,1)


if __name__ == "__main__":
    unittest.main()


# Author · paired_capture · Codex GPT-6 · 01a2bb5d-14c9-7f92-932d-752994d74ae0 · trial-dlq.12.45.24.365
