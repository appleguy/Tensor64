import itertools
import random
import unittest

from instruction_memory import least_loads, places


def brute(order, size, cost, room):
    """Every set after every step, without the shortcut that nothing leaves without need."""
    names = sorted(set(order))
    fits = [frozenset(held) for n in range(len(names) + 1) for held in itertools.combinations(names, n) if sum(size[x] for x in held) <= room]
    states = {frozenset(): 0.}
    for name in order:
        states = {new: min(us + (name not in old) * cost[name] for old, us in states.items() if new - {name} <= old)
                  for new in fits if name in new and any(new - {name} <= old for old in states)}
    return min(states.values())


class InstructionMemory(unittest.TestCase):
    def test_same_as_trying_everything(self):
        pick = random.Random(1)
        for _ in range(60):
            size = {name: pick.randrange(8, 2500, 8) for name in "abcde"}
            cost = {name: pick.uniform(5, 20) for name in size}
            order = pick.choices("abcde", k=14)
            self.assertAlmostEqual(least_loads(order, size, cost)[0], brute(order, size, cost, 4096))

    def test_a_pair_that_fits_stays_while_a_big_one_visits_once(self):
        size, cost = dict(matrix=2272, act=1672, big=2976), dict(matrix=13., act=12., big=27.)
        us, loads, sets = least_loads(["big"] + ["matrix", "act"] * 8, size, cost)
        self.assertEqual(us, 52.)
        at = places(sets, size)
        self.assertTrue(at["matrix"] + 2272 <= at["act"] or at["act"] + 1672 <= at["matrix"])

    def test_no_place_is_said(self):
        size = dict(a=2000, b=2000, c=2000)
        self.assertIsNone(places([{"a", "b"}, {"b", "c"}, {"a", "c"}], size))


if __name__ == "__main__":
    unittest.main()
