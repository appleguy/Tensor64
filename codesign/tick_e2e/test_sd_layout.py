"""Host checks for physical SD extent placement."""

from itertools import pairwise, permutations, product
from random import Random
import unittest

from .sd_layout import solve


def discontinuities(extents, starts, order):
    return sum(
        starts[a] + extents[a][1] != starts[b]
        for a, b in pairwise(order)
    )


class LayoutTest(unittest.TestCase):
    def test_layer_and_head_fixture(self):
        extents = {
            "head": (70, 19),
            "0.q": (89, 5),
            "0.k": (94, 2),
            "0.v": (96, 2),
            "0.o": (98, 5),
            "1.v": (140, 2),
            "1.q": (142, 5),
            "1.o": (147, 5),
            "1.k": (152, 2),
        }
        order = ["0.q", "0.k", "0.v", "0.o", "1.q", "1.k", "1.v", "1.o", "head"]
        starts = solve(extents, order)
        self.assertEqual(discontinuities(extents, starts, order), 2)
        self.assertEqual([starts[name] for name in order[4:8]], [140, 145, 147, 149])
        self.assertEqual(set(starts.values()) & set(range(103, 140)), set())

    def test_matches_exhaustive_optimum_with_repeated_reads(self):
        runs = (("A", "B", "C", "D"), ("E", "F", "G"))
        run_starts = (8193, 9057)
        sizes = dict(zip("ABCDEFG", (11, 13, 3, 9, 2, 25, 8)))

        def place(permuted_runs):
            starts = {}
            for lba, run in zip(run_starts, permuted_runs):
                for name in run:
                    starts[name] = lba
                    lba += sizes[name]
            return starts

        unoptimized = place(runs)
        extents = {name: (lba, sizes[name]) for name, lba in unoptimized.items()}
        valid = list(map(place, product(*(permutations(run) for run in runs))))
        random = Random(64)
        orders = ["ABCABCABC", "ABACABACA", "AAGFGBF", "ECA", ""]
        orders += ["".join(random.choices(list(extents), k=20)) for _ in range(20)]
        for order in orders:
            with self.subTest(order=order):
                starts = solve(extents, order)
                self.assertIn(starts, valid)
                self.assertEqual(
                    discontinuities(extents, starts, order),
                    min(discontinuities(extents, other, order) for other in valid),
                )

    def test_no_eligible_transitions(self):
        self.assertEqual(solve({"x": (1, 1), "y": (2, 2), "z": (6, 1)}, ["y", "z", "x"]),
                         {"x": 3, "y": 1, "z": 6})
        self.assertEqual(solve({}, []), {})
        self.assertEqual(solve({"x": (1, 1), "y": (4, 2)}, ["y", "x"]), {"x": 1, "y": 4})

    def test_invalid_input(self):
        cases = [
            ({"x": (-1, 1)}, [], "invalid"),
            ({"x": (1, 0)}, [], "invalid"),
            ({"x": (1, 2), "y": (2, 2)}, [], "overlapping"),
            ({"x": (1, 2)}, ["z"], "unknown"),
        ]
        for extents, order, message in cases:
            with self.subTest(extents=extents, order=order):
                with self.assertRaisesRegex(ValueError, message):
                    solve(extents, order)


if __name__ == "__main__":
    unittest.main()
