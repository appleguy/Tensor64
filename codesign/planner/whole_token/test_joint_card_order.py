import unittest

from geometry import PlacementError
from io_program import run_program
from prices import CardPrice
from reply import card_program


class CardOrderTest(unittest.TestCase):
    def test_join_requires_a_free_page_before_deadline(self):
        jobs = [dict(id=name, resource="SD", sd_class="default", bytes=1024,
                     starts=1, sector=100+2*i, page=i, page_release=f"use{i}")
                for i,name in enumerate(("a","b"))]
        jobs.extend([dict(id=f"use{i}", resource="fence") for i in range(2)])
        policy = dict(join_lead_us=10, short_skip_sectors=3, short_skip_us=5)
        geometry = dict(pages=[(0,1024),(1024,1024)])
        def score(order, jobs):
            program = card_program(jobs, order, geometry, policy)
            return run_program(program, None, sd_price=lambda key: CardPrice(20,30,120))[1]["SD"]
        self.assertAlmostEqual(score(["a","b"],jobs), 132.4)
        self.assertAlmostEqual(score(["b","a"],jobs), 282.4)
        jobs[1]["page"] = 0
        self.assertAlmostEqual(score(["a","b"],jobs), 162.4)
        jobs[0]["after"] = ["b"]
        with self.assertRaises(PlacementError):
            score(["a","b"],jobs)
