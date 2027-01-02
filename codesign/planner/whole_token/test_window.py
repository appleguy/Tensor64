import random
import unittest

import plan
from test_whole_reply import MACHINE, dense, experts
from window import ahead, both, check, floor, free, latest, listed, loaded, longer, pool, refined, settled, shifted, stretch


def built(work, cpu_us=0., prompt=2, word=1, join_us=None, **more):
    price = dict(source="t", sd_clock_mhz=100, pi=dict(default=dict(rate_MBps=50., fixed_us=20., handover_us=0., irq_us=None, cpu_us=cpu_us)),
                 sd=dict(default=dict(rate_MBps=40., fixed_us=300., jump_us=100., cpu_us=cpu_us)))
    price["pi"]["default"].update({key: more.pop(key) for key in ("queued", "one_block_ahead") if key in more})
    if "starts" in more:
        price["starts"] = more.pop("starts")
    if join_us is not None:
        price["sd"]["default"]["join_us"] = join_us
    return stretch(plan, dict(work, build="t"), {**MACHINE, "build_prices": dict(t=price)}, prompt, 2, word, 0, None, **more)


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

    def test_without_a_transfer_queue_the_cpu_asks_when_the_bus_is_idle(self):
        long, work = {}, dense(2)
        for stage in work["stages"]:
            for block in stage["blocks"]:
                block["home"] = "cart"
        for queued in (True, False):
            jobs = built(work, cpu_us=5., queued=queued)
            for order in (listed, ahead, refined):
                start = order(jobs, 4, 10**6)
                self.assertEqual(check(jobs, start, 4, 10**6), [])
            bus = [(start[name], start[name] + job["ns"]) for name, job in jobs.items() if job["lanes"] == ("PI",)]
            asks = [start[name] for name in jobs if name.endswith("ask bus")]
            inside = any(lo < ask < hi for ask in asks for lo, hi in bus)
            self.assertEqual(inside, queued)
            long[queued] = both(jobs, 4, 10**6)
            self.assertTrue(long[queued]["proven"])
        self.assertLess(long[True]["free_ms"], long[False]["free_ms"])
        with self.assertRaises(ValueError):          # Its cost has to be known.
            built(work, queued=False)

    def test_one_block_ahead_holds_the_rest_of_the_next_matrix_back(self):
        work = dense(2)
        for stage in work["stages"]:
            for k, block in enumerate(stage["blocks"]):
                block.update(home="cart", name=f"{stage['op']} {'ab'[k // 2]} {k % 2}")
        jobs = built(work, cpu_us=5., one_block_ahead=True)
        # Block 1 of a matrix waits for the first launch of its own; block 0 of the next one for the last launch of this one.
        self.assertIn("0.0.0 rsp", jobs["0.1.0 ask bus"]["after"])
        self.assertIn("0.1.0 rsp", jobs["0.2.0 ask bus"]["after"])
        self.assertIn("0.2.0 rsp", jobs["0.3.0 ask bus"]["after"])
        self.assertNotIn("0.0.0 rsp", built(work, cpu_us=5.)["0.1.0 ask bus"]["after"])
        for stage in work["stages"]:                 # A stage may ask in its own way.
            stage["transfers"] = dict(one_block_ahead=False, queued=True)
        free_ = built(work, cpu_us=5., one_block_ahead=True, queued=False)
        self.assertNotIn("0.0.0 rsp", free_["0.1.0 ask bus"]["after"])
        self.assertEqual(free_["0.1.0 ask bus"]["lanes"], ("CPU",))
        work["stages"][0]["transfers"] = dict(chain=True)
        with self.assertRaises(ValueError):
            built(work, cpu_us=5.)
        for order in (listed, ahead):
            self.assertEqual(check(jobs, order(jobs, 4, 10**6), 4, 10**6), [])

    def test_cpu_work_takes_longer_beside_a_transfer(self):
        job = lambda lane, ns, rank, **more: dict(lanes=(lane,), ns=ns, after=[], rank=rank, **more)
        jobs = dict(c=job("CPU", 1000, 0, beside=200), b=job("PI", 500, 1))
        grown, start = settled(ahead, jobs, 1, 1)
        self.assertEqual(start, dict(c=0, b=0))      # The bus works half the time or a little less.
        self.assertTrue(1090 <= grown["c"]["ns"] <= 1110)
        self.assertEqual(settled(ahead, dict(c=jobs["c"]), 1, 1)[0]["c"]["ns"], 1000)
        self.assertEqual(settled(ahead, dict(jobs, b=job("PI", 5000, 1)), 1, 1)[0]["c"]["ns"], 1200)
        row = both(jobs, 1, 1)
        self.assertEqual((row["free_ms"], row["bound_ms"], row["proven"]), (.0012, .001, False))
        work = card(dense(1))
        work["stages"][0]["blocks"][0]["cpu_beside"] = 2.
        self.assertEqual([job["beside"] for job in built(work).values() if "beside" in job], [2000])

    def test_cpu_work_takes_longer_while_the_rsp_moves_data(self):
        job = lambda lane, ns, rank, **more: dict(lanes=(lane,), ns=ns, after=[], rank=rank, **more)
        # Both at once cost what both cost, not the sum; half of the RSP's time moving data costs half of the rest.
        def three(moves, both):
            return settled(ahead, dict(c=job("CPU", 1000, 0, beside=100, beside_rsp=400, beside_both=both), p=job("PI", 5000, 1),
                                       r=job("RSP", 5000, 2, moves=moves)), 1, 1)[0]["c"]["ns"]
        for moves, both, want in ((5000, 800, 1800), (5000, 450, 1450), (2500, 800, 1450)):
            self.assertAlmostEqual(three(moves, both), want, delta=20)
        # Times that have not settled grow to their most; a job that runs beside nothing keeps its own.
        jobs = dict(c=job("CPU", 1000, 0, beside=200), b=job("PI", 500, 1), d=dict(job("CPU", 1000, 2, beside=200), after=["b", "c"]))
        grown = settled(ahead, jobs, 1, 1, rounds=0)[0]
        self.assertEqual((grown["c"]["ns"], grown["d"]["ns"]), (1200, 1000))
        slowed = lambda **r: settled(ahead, dict(c=job("CPU", 1000, 0, beside_rsp=400), r=job("RSP", 5000, 1, **r)), 1, 1)[0]["c"]["ns"]
        self.assertEqual(slowed(moves=5000), 1400)   # It moves data all the time.
        self.assertTrue(1195 <= slowed(moves=2500) <= 1210)
        self.assertEqual(slowed(), 1000)
        work = card(dense(1))
        work["stages"][0]["blocks"][0].update(cpu_beside_rsp=2., rsp_moves=3.)
        jobs = built(work).values()
        self.assertEqual(([j["beside_rsp"] for j in jobs if "beside_rsp" in j], [j["moves"] for j in jobs if "moves" in j]), ([2000], [3000]))

    def test_one_thread_can_use_results_one_launch_behind(self):
        work = card(dense(1))
        row = work["stages"][0]["blocks"][0]
        work["stages"][0]["blocks"] = [dict(row, name=f"m {k}", cpu=50., rsp=100.) for k in range(3)]
        strict, behind = (built(work, one_thread=rule) for rule in (True, "behind"))
        run = lambda jobs, k: next(n for n in jobs if n.endswith(f".{k}.0 rsp"))
        cpu = lambda jobs, k: next(n for n in jobs if n.endswith(f".{k}.0 cpu"))
        self.assertIn(cpu(strict, 0), strict[run(strict, 1)]["after"])
        self.assertNotIn(cpu(behind, 0), behind[run(behind, 1)]["after"])
        self.assertIn(run(behind, 0), behind[run(behind, 1)]["after"])
        for jobs in (strict, behind):
            self.assertEqual(check(jobs, listed(jobs, 4, 10**7), 4, 10**7), [])

    def test_free_order_is_safe_and_never_longer(self):
        jobs = built(experts(3), picks=[{str(k): [0, 1] for k in range(3)}]*3)
        room = 2*max(job.get("space", 0) for job in jobs.values())
        found = both(jobs, 2, room, seconds=10)
        self.assertLessEqual(found["free_ms"], found["listed_ms"])
        self.assertLessEqual(found["bound_ms"], found["free_ms"] + 1e-6)
        self.assertGreaterEqual(found["bound_ms"], max(found["busy_ms"].values()) - 1e-6)

    def test_the_floor_is_the_best_window_and_never_above_the_best_order(self):
        import random
        from itertools import permutations
        rng = random.Random(7)
        for _ in range(60):
            jobs = {}
            for k in range(6):
                after = [f"j{x}" for x in range(k) if rng.random() < .3]
                jobs[f"j{k}"] = dict(lanes=(("A",), ("B",), ("A", "B"))[rng.randrange(3)], ns=rng.randint(1, 9), after=after, rank=k)
            early, left = {}, {}
            for n, job in jobs.items():
                early[n] = max((early[o] + jobs[o]["ns"] for o in job["after"]), default=0)
            for n in reversed(jobs):
                left[n] = max((left[o] + jobs[o]["ns"] for o in jobs if n in jobs[o]["after"]), default=0)
            want = max(early[n] + job["ns"] + left[n] for n, job in jobs.items())
            for lane in "AB":
                for a in early.values():
                    for t in left.values():
                        some = [n for n, job in jobs.items() if lane in job["lanes"] and early[n] >= a and left[n] >= t]
                        if some:
                            want = max(want, a + t + sum(jobs[n]["ns"] for n in some))
            self.assertEqual(floor(jobs), want)
            best = 10**9
            for order in permutations(jobs):
                free_at, end = dict(A=0, B=0), {}
                for n in order:
                    if any(o not in end for o in jobs[n]["after"]):
                        break
                    begin = max([free_at[x] for x in jobs[n]["lanes"]] + [end[o] for o in jobs[n]["after"]])
                    end[n] = begin + jobs[n]["ns"]
                    free_at.update({x: end[n] for x in jobs[n]["lanes"]})
                else:
                    best = min(best, max(end.values()))
            self.assertLessEqual(floor(jobs), best)

    def test_the_floor_counts_pieces_that_land_during_a_read(self):
        jobs = dict(read=dict(lanes=("SD",), ns=100, after=[], rank=0), piece=dict(lanes=(), ns=0, after=["read"], at=30, rank=1),
                    run=dict(lanes=("RSP",), ns=90, after=["piece"], rank=2))
        self.assertEqual(floor(jobs), 120)

    def test_a_card_read_takes_the_page_in_another_bank(self):
        read = lambda rank, banks, **more: dict(lanes=("SD",), ns=1000, after=[], rank=rank, beside=40, same=100, data=1000, banks=banks, **more)
        move = lambda rank, **more: dict(lanes=("PI",), ns=1000, rank=rank, space=1, **more)
        def plan(banks):
            jobs = dict(a=read(0, banks, until=["ma"]), ma=move(1, after=["a"], source="a", until="ra"), b=read(2, banks, until=["mb"]),
                        mb=move(3, after=["b"], source="b", until="rb"), ra=dict(lanes=("RSP",), ns=10, after=["ma"], rank=4), rb=dict(lanes=("RSP",), ns=10, after=["mb"], rank=5))
            jobs, start = settled(ahead, jobs, 2, 2)
            self.assertEqual(check(jobs, start, 2, 2), [])
            return jobs
        apart, together = plan((0, 1)), plan((3, 3))
        self.assertNotEqual(apart["a"]["page"], apart["b"]["page"])
        self.assertEqual(apart["a"]["ns"], 1000)     # Nothing moves beside the first read.
        self.assertTrue(1035 <= apart["b"]["ns"] <= 1045, apart["b"]["ns"])
        self.assertTrue(1130 <= together["b"]["ns"] <= 1140, together["b"]["ns"])
        # A home in the bank being written clashes too.
        home = dict(a=read(0, (2,), until=["ma"]), ma=move(1, after=["a"], source="a", until="ra"), ra=dict(lanes=("RSP",), ns=10, after=["ma"], rank=2),
                    h=move(3, after=[], bank=2, until="rh"), rh=dict(lanes=("RSP",), ns=10, after=["h"], rank=4))
        self.assertGreaterEqual(settled(ahead, home, 1, 2)[0]["a"]["ns"], 1130)

    def test_a_plan_shifted_for_longer_times_stays_legal(self):
        import random
        rng = random.Random(3)
        for seed in range(20):
            jobs = built(experts(3), picks=[{str(k): [0, 1] for k in range(3)}]*3)
            room = 2*max(job.get("space", 0) for job in jobs.values())
            start = ahead(jobs, 2, room)
            self.assertEqual(shifted(jobs, jobs, start).keys(), start.keys())
            self.assertLessEqual(max(shifted(jobs, jobs, start).values()), max(start.values()))
            grown = longer(jobs, {name: job["ns"] + rng.randint(0, job["ns"]) for name, job in jobs.items() if rng.random() < .5})
            self.assertEqual(check(grown, shifted(grown, jobs, start), 2, room), [])

    def test_picked_items_have_their_own_way_to_start_and_their_own_order(self):
        from window import STARTS
        work = card(experts(1))
        for block in work["stages"][0]["blocks"]:
            block["name"] += " down"
            block["alone_cpu_us"] = 100.             # Work on what the item's blocks before it made.
        starts = {"a": dict(ask_us=30., source="t"), "b": dict(ask_us=7., source="t")}
        jobs = built(work, picks=[{"0": [0, 1]}]*3, starts=starts, where=((STARTS[0], "b"), (STARTS[1], "a")), read_blocks=2)
        self.assertEqual({job["ns"] for name, job in jobs.items() if name.endswith("ask bus")}, {7000})
        # One card read brings both items, and neither waits for the other's work.
        second = next(job for name, job in jobs.items() if name.endswith("0.1 alone"))
        self.assertFalse([name for name in second["after"] if "0.0" in name])

    def test_one_interrupt_a_block_against_one_a_list(self):
        from window import STARTS
        starts = {"each": dict(ask_us=5., source="test"), "chain": dict(list_us=8., irq_us=2., gap_us=1., ask_low_us=0., ask_high_us=3., source="test")}
        made = lambda way: built(experts(2), picks=[{str(k): [0, 1] for k in range(2)}]*3, starts=starts, where=tuple((name, way) for name in STARTS))
        each, chain = made("each"), made("chain")
        asks = lambda jobs: sum(job["ns"] for name, job in jobs.items() if name.endswith("ask bus"))
        buses = [name for name in each if name.endswith(" bus") and not name.endswith("ask bus")]
        self.assertEqual(asks(each), 5000 * len(buses))
        self.assertLess(asks(chain), 8000 * len(buses) + 1)
        for name in buses:
            self.assertEqual(chain[name]["ns"], each[name]["ns"] + 1000)
            self.assertEqual(chain[name]["steals"], 2000)
        room = 4*max(job.get("space", 0) for job in chain.values())
        grown, start = settled(ahead, chain, 2, room)
        self.assertEqual(check(grown, start, 2, room), [])
        with self.assertRaises(ValueError):
            made("nobody")

    def test_an_interrupt_lengthens_the_cpu_job_it_falls_in(self):
        job = lambda lane, ns, rank, **more: dict(lanes=(lane,), ns=ns, after=[], rank=rank, **more)
        jobs = dict(c=job("CPU", 1000, 0), b=job("PI", 300, 1, steals=50), d=job("PI", 300, 2, steals=50))
        grown, start = settled(ahead, jobs, 1, 1)
        self.assertTrue(1100 <= grown["c"]["ns"] <= 1110, grown["c"]["ns"])
        self.assertEqual(settled(ahead, dict(c=jobs["c"]), 1, 1)[0]["c"]["ns"], 1000)

    def test_no_plan_has_more_interrupts_than_the_bound_allows(self):
        from window import beside, extras
        rng = random.Random(3)
        for _ in range(300):
            jobs, at, start = {}, 0, {}
            for k in range(rng.randrange(1, 12)):    # Transfers with no pause between them, a tiny one now and then.
                ns = rng.choice((20, 100, 300))
                jobs[f"b{k}"] = dict(lanes=("PI",), ns=ns, after=[], rank=k, steals=50)
                start[f"b{k}"], at = at, at + ns
            plain = rng.randrange(1, 800)
            jobs["c"], start["c"] = dict(lanes=("CPU",), ns=plain, after=[], rank=99), rng.randrange(0, at + 60)
            most = plain + extras(jobs)["c"]
            for _ in range(20):                      # Grow the job as far as the interrupts beside it ask.
                need = beside(jobs, start)[0]["c"]
                self.assertLessEqual(need, most)
                jobs["c"] = dict(jobs["c"], ns=max(need, jobs["c"]["ns"]), plain=plain)

    def test_a_block_across_two_card_reads_takes_two_starts(self):
        whole, split = experts(2), experts(2)
        for stage in split["stages"]:
            for block in stage["blocks"]:
                block["pieces"] = [512, block["bytes"] - 512]
        picks = [{str(k): [0, 1] for k in range(2)}]*3
        one, two = (built(work, picks=picks, cpu_us=5.) for work in (whole, split))
        asks = lambda jobs: sum(name.endswith("ask bus") for name in jobs)
        buses = lambda jobs: sum(job["ns"] for name, job in jobs.items() if name.endswith(" bus") and not name.endswith("ask bus"))
        self.assertEqual(asks(two), 2 * asks(one))
        self.assertAlmostEqual(buses(two) - buses(one), 20000 * asks(one), delta=asks(two))      # only the fixed part comes twice
        room = 2*max(job.get("space", 0) for job in two.values())
        self.assertEqual(room, 2*max(job.get("space", 0) for job in one.values()))
        self.assertEqual(check(two, ahead(two, 2, room), 2, room), [])
        split["stages"][-1]["blocks"][0]["pieces"] = [1, 2]
        with self.assertRaises(ValueError):
            built(split, picks=picks)

    def test_program_loads_follow_the_order_the_rsp_runs_in(self):
        job = lambda name, rank, size, **more: dict(lanes=("RSP",), ns=100, after=[], rank=rank, program=(name, size, 10), **more)
        jobs = dict(a=job("x", 0, 3000), b=job("y", 1, 3000), c=job("x", 2, 3000), d=job("z", 3, 1000), e=job("x", 4, 3000))
        start = dict(a=0, b=100, c=200, d=300, e=400)
        rows = loaded(jobs, start)
        self.assertEqual([rows[name]["ns"] for name in "abcde"], [110, 110, 110, 110, 100])      # z fits beside x
        again = loaded(rows, dict(a=0, c=100, e=200, d=300, b=400))                              # never charged twice
        self.assertEqual([again[name]["ns"] for name in "abcde"], [110, 110, 100, 110, 100])
        found, start = settled(ahead, jobs, 1, 1)
        self.assertEqual(check(found, start, 1, 1), [])
        self.assertEqual(max(start[name] + row["ns"] for name, row in found.items()), 540)
        self.assertEqual(both(jobs, 1, 1, seconds=5)["bound_ms"], 500 / 1e6)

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

    def routed(self):
        """Two layers of: a step for every position, which then names two of five items to read from the card."""
        base, work = dense(2), experts(2)
        work["stages"] = [stage for k in range(2) for stage in (dict(base["stages"][k], op=f"route {k}"), dict(work["stages"][k], known_after=f"route {k}"))]
        for stage in work["stages"]:
            for block in stage["blocks"]:
                block["home"] = "card"
        return work, [{"0": [0, 1], "1": [0, 1]}, {"0": [1, 2], "1": [2, 3]}, {"0": [3, 4], "1": [1, 4]}, {"0": [0, 4], "1": [1, 2]}, {"0": [0, 1], "1": [0, 1]}]

    def test_landed_blocks_serve_the_later_positions_too(self):
        work, picks = self.routed()
        for stage in work["stages"]:
            for block in stage["blocks"]:
                block["home"] = "cart"
        twice, once = (built(work, prompt=4, word=0, picks=picks, scouts=1, share=share) for share in (0, 99))
        moves = lambda jobs: sum("PI" in job["lanes"] for job in jobs.values())
        runs = lambda jobs: sum(job["lanes"] == ("RSP",) for job in jobs.values())
        shared = [job for job in once.values() if "PI" in job["lanes"] and isinstance(job["until"], list)]
        self.assertTrue(shared)
        self.assertEqual(moves(twice) - moves(once), len(shared))
        self.assertEqual(runs(twice), runs(once))
        room = 8 * max(job.get("space", 0) for job in once.values())
        for plan_ in (listed(once, 8, room), ahead(once, 8, room)):
            self.assertEqual(check(once, plan_, 8, room), [])

    def test_a_piece_moves_while_the_rest_of_its_read_arrives(self):
        work = dense(2)
        for stage in work["stages"]:
            for k, block in enumerate(stage["blocks"]):
                block.update(home="card", pool=block["name"])
        work["pool"] = [dict(name=block["name"], bytes=block["bytes"], uses=1, home="card") for stage in work["stages"] for block in stage["blocks"]]
        whole, early = (built(work, join_us=join) for join in (None, 1.))
        pieces = [name for name, job in early.items() if "at" in job]
        self.assertTrue(pieces)
        room = 8 * max(job.get("space", 0) for job in early.values())
        for order in listed, ahead:
            old, new = order(whole, 8, room), order(early, 8, room)
            self.assertEqual(check(early, new, 8, room), [])
            self.assertLess(max(new[n] + job["ns"] for n, job in early.items()), max(old[n] + job["ns"] for n, job in whole.items()))
            self.assertTrue(check(early, {**new, pieces[0]: new[pieces[0]] - 1}, 8, room))
        best, low, proven = free(early, 8, room, ahead(early, 8, room), seconds=30)
        self.assertEqual(check(early, best, 8, room), [])

    def test_latest_starts_as_priorities_never_make_a_plan_longer(self):
        work, picks = self.routed()
        for scouts in 0, 1, 2:
            jobs = built(work, prompt=4, word=0, picks=picks, scouts=scouts)
            room = 6 * max(job.get("space", 0) for job in jobs.values())
            end = lambda plan_: max(plan_[name] + job["ns"] for name, job in jobs.items())
            first, better = ahead(jobs, 4, room), refined(jobs, 4, room)
            self.assertLessEqual(end(better), end(first))
            self.assertEqual(check(jobs, better, 4, room), [])
            late = latest(jobs, first)
            self.assertTrue(all(late[name] >= first[name] for name in jobs))

    def test_first_positions_run_ahead(self):
        work, picks = self.routed()
        plain = built(work, prompt=4, word=0, picks=picks)
        jobs = built(work, prompt=4, word=0, picks=picks, scouts=1)
        runs = lambda jobs, op: sum(name.startswith(f"{op}.") and job["lanes"] == ("RSP",) for name, job in jobs.items())
        reads = lambda jobs: sum(job["lanes"] == ("SD",) for job in jobs.values())
        self.assertEqual((runs(jobs, 1), runs(jobs, 3)), (runs(plain, 1), runs(plain, 3)))     # Items run once for everyone.
        self.assertEqual(runs(jobs, "2a") + runs(jobs, "2b"), 2*runs(plain, 2))
        self.assertEqual(reads(jobs), reads(plain))                                              # No block is read twice.

        def before(name):
            found, look = set(), [name]
            while look:
                for other in jobs[look.pop()]["after"]:
                    if other not in found:
                        found.add(other)
                        look.append(other)
            return found
        items = lambda names: {name for name in names if name.startswith("1.") and name.endswith("cpu")}
        self.assertEqual(len(items(before("2a cpu"))), 2)   # The first position waits for its own two items,
        self.assertEqual(len(items(before("2b cpu"))), 5)   # the rest for all of them
        self.assertIn("2a.0.0 cpu", before("2b cpu"))       # and for what the first one left behind.
        self.assertIn("1b cpu", before(sorted(items(before("2a cpu")))[0]))    # Item 0 serves later positions too.
        room = 4*max(job.get("space", 0) for job in jobs.values())
        for order in (listed, ahead):
            self.assertEqual(check(jobs, order(jobs, 4, room), 4, room), [])

    def test_running_ahead_needs_later_positions(self):
        work, picks = self.routed()
        for more in (dict(word=0, scouts=4), dict(word=1, scouts=1)):
            with self.assertRaises(ValueError):
                built(work, prompt=4, picks=picks, **more)

    def test_a_cold_start_keeps_what_it_reads(self):
        """Each weight comes from the card once, whatever memory it then lives in; the whole reply is in order."""
        work = dense(2)
        for stage in work["stages"]:
            for block in stage["blocks"]:
                del block["home"]
                block["pool"] = block["name"]
        work["pool"] = [dict(name=block["name"], bytes=block["bytes"], uses=1) for stage in work["stages"] for block in stage["blocks"]]
        work["pool"][0]["home"], work["pool"][1]["home"], work["pool"][2]["home"] = "ram", "cart", "card"
        space = (4, 2, "first")
        warm, cold = (built(work, word=None, space=space, cold=start, read_blocks=1) for start in (False, True))
        count = lambda jobs, lane: sum(job["lanes"] == (lane,) for job in jobs.values())
        passes = 2
        self.assertEqual(count(warm, "SD"), passes)          # Only the weight that lives on the card.
        self.assertEqual(count(cold, "SD"), passes + 6)      # Plus one read of each other weight not given in RDRAM.
        self.assertEqual(count(warm, "PI"), 2*passes)
        self.assertEqual(count(cold, "PI"), 2*passes + 5)    # Five go on to RDRAM once.
        for jobs in (warm, cold):
            landing = 4*max(job.get("space", 0) for job in jobs.values())
            room = pool(jobs, landing)               # Homes lend their room until their weights come.
            self.assertEqual(sum("stays" in job for job in jobs.values()), 5 if jobs is cold else 0)
            self.assertEqual(room > landing, jobs is cold)
            for order in (listed, ahead):
                self.assertEqual(check(jobs, order(jobs, 2, room), 2, room), [])
        with self.assertRaises(ValueError):
            built(work, word=1, space=space, cold=True)

    def test_every_block_has_an_address_that_nobody_else_uses(self):
        from addresses import slots
        from window import slotted
        sizes = [1600, 1200, 800, 100]                   # Mixed sizes: free bytes alone would not be one free piece.
        jobs = {}
        for k in range(40):
            jobs[f"m{k}"] = dict(lanes=("PI",), ns=10, after=[], rank=2*k, space=sizes[k % 4], until=f"r{k}")
            jobs[f"r{k}"] = dict(lanes=("RSP",), ns=17, after=[f"m{k}"], rank=2*k + 1)
        slotted(jobs, 1600)
        room = pool(jobs, 4*1600)
        self.assertEqual(room, 3*1600)
        start = ahead(jobs, 2, room)
        self.assertEqual(check(jobs, start, 2, room), [])
        rows = {n: dict(start=start[n], end=start[job["until"]] + 17) for n, job in jobs.items() if job.get("space")}
        at = slots(rows, 1600, 3)
        for a in rows:
            for b in rows:
                if a < b and at[a] == at[b]:
                    self.assertTrue(rows[a]["end"] <= rows[b]["start"] or rows[b]["end"] <= rows[a]["start"])
        with self.assertRaises(ValueError):
            slots({n: dict(start=0, end=1) for n in "abcd"}, 1600, 3)
        for n in jobs:                                   # Too many small blocks at once are refused.
            if jobs[n].get("bytes") == 100:
                jobs[n]["bytes"] = 1601
        self.assertTrue(any("shared slot" in row for row in check(jobs, start, 2, room)))

    def test_a_cold_bound_loads_everything_once(self):
        from whole_reply import bound
        work = dense(2)
        for stage in work["stages"]:
            for block in stage["blocks"]:
                del block["home"]
                block["pool"] = block["name"]
        blocks = [block for stage in work["stages"] for block in stage["blocks"]]
        work["pool"] = [dict(name=block["name"], bytes=block["bytes"], uses=1) for block in blocks]
        warm, cold = (bound(plan, work, MACHINE, 3, 4, cold=start)["floors_ms"]["reply"] for start in (False, True))
        size = sum(block["bytes"] for block in blocks)
        self.assertEqual((warm["PI"], warm["SD"]), (0, 0))   # All of it fits in RDRAM.
        bus, card = plan.PRICE.pi["default"], plan.PRICE.sd["default"]
        self.assertAlmostEqual(cold["PI"], sum(bus.occupancy(block["bytes"]) + bus.handover_us for block in blocks) / 1000)
        self.assertAlmostEqual(cold["SD"], (size / card.rate_MBps + card.fixed_us) / 1000)        # All neighbours: one start.
        # A block nobody reads between two neighbours costs a start, or its own bytes when that is less.
        for spare in (512, 10**7):
            work["pool"].insert(1, dict(name="spare", bytes=spare, uses=1))
            more = bound(plan, work, MACHINE, 3, 4, cold=True)["floors_ms"]["reply"]["SD"] - cold["SD"]
            self.assertAlmostEqual(more, min(card.fixed_us, spare / card.rate_MBps) / 1000)
            del work["pool"][1]

    def test_no_plan_beats_the_floor(self):
        import places
        from test_places import small
        from whole_reply import bound
        for cold in (False, True):
            task = places.prepare(small(), MACHINE, 3, 4, picks=None, where=(), cold=cold)
            low = bound(plan, small(), MACHINE, 3, 4, cold=cold)["ms"]
            for point in places.starts(task):
                whole, _, problem = places.replay(task, places.fitted(point, task), 4)
                if problem is None:
                    self.assertGreaterEqual(whole, low - 1e-6)

    def test_weights_that_always_stay_leave_less_room(self):
        from whole_reply import bound, reply_work
        def floor(held):
            work = dense(2)
            for stage in work["stages"]:
                for block in stage["blocks"]:
                    del block["home"]
                    block["pool"] = block["name"]
            blocks = [block for stage in work["stages"] for block in stage["blocks"]]
            work["pool"] = [dict(name=block["name"], bytes=block["bytes"], uses=1) for block in blocks]
            size = sum(block["bytes"] for block in blocks)
            plan.configure(reply_work(work, 3, 4)[0], MACHINE)
            room = plan.RAM[1] - plan.RAM[0] - sum(row["bytes"] for row in work["ram_fixed"])
            if held:                                     # All but half of the weights' room is taken for good.
                work["pool"].append(dict(name="held", bytes=room - size // 2, uses=1, home="ram"))
            return bound(plan, work, MACHINE, 3, 4)["floors_ms"]["reply"]["PI"], size, room
        self.assertEqual(floor(False)[0], 0)
        self.assertGreater(floor(True)[0], 0)

    def test_the_parts_of_a_prompt_add_up(self):
        from whole_reply import reply_work
        whole, passes = reply_work(dense(), 5, 2, batch=(1, 4))
        self.assertEqual(passes, 2)
        with self.assertRaises(ValueError):
            reply_work(dense(), 5, 2, batch=(1, 3))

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
