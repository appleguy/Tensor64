import itertools
import random
import unittest

import data_memory as d
import formula


def brute(order, layouts, room):
    """Every layout and every kept set at every step."""
    best = [float("inf")]

    def go(at, held, us):
        if us >= best[0]:
            return
        if at == len(order):
            best[0] = us
            return
        name, version, times = order[at]
        for row in layouts[name]:
            mine = {(name, version, data, size) for data, size in row["stays"].items()}
            cost = row["us"] * times - sum(formula.dma(k[3]) for k in held & mine) - (times - 1) * sum(formula.dma(k[3]) for k in mine)
            others = sorted(held - mine)
            for n in range(len(others) + 1):
                for kept in itertools.combinations(others, n):
                    if row["bytes"] + sum(k[3] for k in kept) <= room:
                        go(at + 1, set(kept) | mine, us + cost)
    go(0, set(), 0.)
    return best[0]


class Layouts(unittest.TestCase):
    def test_all_fit_and_have_a_built_one(self):
        for name, rows in d.table().items():
            with self.subTest(name):
                self.assertTrue(any(row["built"] for row in rows))
                for row in rows:
                    self.assertLessEqual(row["bytes"], d.ROOM)
                    self.assertLessEqual(sum(row["stays"].values()), row["bytes"])
                    self.assertGreater(row["us"], sum(formula.dma(size) for size in row["stays"].values()))

    def test_over_four_kilobytes_is_refused(self):
        row = dict(name="big", bytes=4104, us=1., standing="formula", stays={}, built=False)
        self.assertEqual(d.useful([dict(row)]), [])
        with self.assertRaisesRegex(ValueError, "4104 B is more than 4096"):
            d.least_time([("x", 0, 1)], {"x": [row]})

    def test_best_use_equals_brute_force(self):
        random.seed(1)
        for _ in range(60):
            layouts = {name: [dict(name=str(i), bytes=random.choice((1500, 2500, 3500, 4000)), us=random.uniform(20, 40), standing="", built=False,
                                   stays=random.choice(({}, {"input": 1024}, {"input": 512, "table": 256}))) for i in range(random.randint(1, 3))] for name in "abc"}
            order = [(random.choice("abc"), random.randint(0, 1), random.randint(1, 3)) for _ in range(5)]
            self.assertAlmostEqual(d.least_time(order, layouts)[0], brute(order, layouts, 4096), places=6)


if __name__ == "__main__":
    unittest.main()
