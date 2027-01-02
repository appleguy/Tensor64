import itertools
import random
import unittest

import places
import plan
from duties import program
from test_window import MACHINE, dense
from whole_reply import FREED, HOLD, PASS, bound
from window import pool


def small():
    work = dense(2)
    for stage in work["stages"]:
        for block in stage["blocks"]:
            del block["home"]
            block["pool"] = block["name"]
    blocks = [block for stage in work["stages"] for block in stage["blocks"]]
    work["pool"] = [dict(name=block["name"], bytes=block["bytes"], uses=1) for block in blocks]
    return work


class PlacesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.task = places.prepare(small(), MACHINE, 3, 4, picks=None, where=(), cold=True)

    def test_the_number_of_positions_ahead_can_be_held(self):
        rng, task = random.Random(2), dict(self.task, ahead=0)
        point = places.fitted((8, 4, 2, (), 1, task["where"], 2, False), task)
        for _ in range(40):
            point = places.fitted(places.near(point, task, rng), task)
            self.assertEqual((point[2], point[6]), (0, 0))

    def test_named_weights_stay_and_others_need_not(self):
        step = next(iter(self.task["names"]))
        names = self.task["names"][step]
        places.replay(self.task, (4, 4, 0, ((step, len(names)),), 2, self.task["where"], 0, False), 3)
        homes, _ = plan.shelve(4, 2, 4, tuple(names) + ("a name of another option",))
        self.assertTrue(all(homes[name] == "ram" for name in names))

    def test_a_prompt_in_parts_launches_more_and_still_names_every_word(self):
        ways = {each: tuple((dict(self.task["where"]) | {PASS: each}).items()) for each in self.task["choices"][PASS]}
        self.assertEqual(list(ways), [3, 2, 1])
        launches, ends = {}, {}
        for each, way in ways.items():
            point = (4, 4, 0, (), 2, way, 0, False)
            jobs = places.build(self.task, point, 4)
            self.assertEqual({places.word_of(job, self.task["stages"]) for job in jobs}, {0, 1, 2, 3})
            launches[each] = sum(job["lanes"] == ("RSP",) for job in jobs.values())
            whole, ends[each], problem = places.replay(self.task, point, 4)
            self.assertIsNone(problem)
            self.assertGreaterEqual(whole, bound(plan, self.task["work"], MACHINE, 3, 4, cold=True)["ms"])
        self.assertLess(launches[3], launches[2])      # This small model stays in RDRAM, so only launches repeat.
        self.assertLess(launches[2], launches[1])
        self.assertLess(ends[3], ends[1])
        self.assertEqual(places.fitted((4, 4, 2, (), 2, ways[1], 2, False), self.task)[2], 0)     # Parts do not run ahead.

    def test_memory_can_change_hands_after_the_first_word(self):
        work = small()
        work["ram_fixed"] = [*work["ram_fixed"], dict(name="areas", bytes=0, bytes_per_batch_position=5000)]
        work["pool"] = [dict(row, home="cart") for row in work["pool"]]
        task = places.prepare(work, MACHINE, 3, 4, picks=None, where=(), cold=False)
        found = {}
        for freed, hold in itertools.product(task["choices"][FREED], ("none", ("first", 1), ("spread", 2), ("last", 2))):
            point = (8, 4, 0, (), 2, tuple((dict(task["where"]) | {FREED: freed, HOLD: hold}).items()), 0, False)
            jobs = places.build(task, point, 4)
            areas, lent = ([name for name, job in jobs.items() if key in job] for key in ("work", "lent"))
            self.assertEqual(len(areas), -(-15000 // plan.SLOT) if freed == "landing space" else 0)
            self.assertEqual(len(lent), 0 if hold == "none" else hold[1])
            self.assertEqual(pool(jobs, 8 * plan.SLOT), (8 + len(areas)) * plan.SLOT)
            self.assertTrue(all(places.word_of(name, task["stages"]) == 1 for name in lent))
            found[freed, hold] = places.replay(task, point, 4)
            self.assertIsNone(found[freed, hold][2])
        for freed in task["choices"][FREED]:
            self.assertLess(found[freed, ("spread", 2)][0], found[freed, "none"][0])

    def test_a_short_replay_is_close_to_the_full_reply(self):
        point = (4, 4, 0, (), 2, self.task["where"], 0, False)
        short, full = places.replay(self.task, point, 3), places.replay(self.task, point, 4)
        self.assertIsNone(full[2])
        self.assertLess(abs(short[0] / full[0] - 1), .05)      # Later words grow a little with the history.

    def test_a_program_that_looks_less_often_is_never_faster_here(self):
        jobs = places.build(self.task, (4, 4, 0, (), 2, self.task["where"], 0, False), 4)
        needs = program(jobs, 4, pool(jobs, 4 * plan.SLOT), [stage["op"] for stage in plan.S][:self.task["stages"]], 4)
        self.assertGreater(needs["ms_lost_if_the_cpu_waits_for_each_transfer"]["bus"], 0)
        self.assertGreaterEqual(needs["ms_lost_if_it_looks_only_between_cpu_jobs"]["bus"], 0)
        self.assertLessEqual(set(needs["next_work_while_the_cpu_computes"]), {"first word", "later words"})

    def test_a_stretch_of_a_plan_is_solved_to_a_proof(self):
        point = (4, 4, 0, (), 2, self.task["where"], 0, False)
        for word in 0, 1:
            row = places.part(self.task, point, word, 0, 2, seconds=30)
            self.assertTrue(row["proven"])
            self.assertLessEqual(row["free_ms"], row["listed_ms"])

    def test_a_preloaded_start_is_never_slower_than_a_cold_one(self):
        task = dict(self.task, cold=False)
        for point in places.starts(self.task):
            cold, late = places.replay(self.task, point, 4), places.replay(task, (*point[:7], True), 4)
            if cold[2] is None and late[2] is None:
                self.assertLessEqual(late[0], cold[0] + 1e-6)

    def test_plans_name_only_what_fits(self):
        rng, point = random.Random(1), (4, 4, 0, (), 2, self.task["where"], 0, False)
        for _ in range(200):
            point = places.fitted(places.near(point, self.task, rng), self.task)
            used = point[0] * self.task["landing"] + sum(count * self.task["sizes"][step] for step, count in point[3])
            self.assertLessEqual(used, max(self.task["room"], point[0] * self.task["landing"]))
            self.assertTrue(0 <= point[2] < self.task["prompt"])

    def test_a_plan_of_another_build_can_start_a_search(self):
        step = next(iter(self.task["names"]))
        task = dict(self.task, choices={"way": ("a", "b")}, where=(("way", "a"),))
        point = places.fitted((4, 4, 0, (("a step of the other build", 3), (step, 1)), 2, (("way", "gone"),), 0, False), task)
        self.assertEqual(point[3], ((step, 1),))
        self.assertEqual(point[5], (("way", "a"),))

    def test_the_floor_takes_the_cheapest_way_to_start_a_transfer(self):
        from places import cheapest
        price = dict(pi=dict(default=dict(rate_MBps=50., cpu_us=35.)))
        self.assertIs(cheapest(machine := {"build_prices": dict(t=price)}, "t"), machine)
        offered = dict(each=dict(ask_us=35., source="t"), chain=dict(list_us=30., irq_us=4., source="t"))
        self.assertEqual(cheapest({"build_prices": dict(t=dict(price, starts=offered))}, "t")["build_prices"]["t"]["pi"]["default"]["cpu_us"], 4.)
        self.assertEqual(price["pi"]["default"]["cpu_us"], 35.)


if __name__ == "__main__":
    unittest.main()
