import unittest

import plan
from io_program import run_program
from prices import CardPrice
from replay_idle import card_idle, program_reads


def read(name, known, space, start, end):
    return dict(name=name, known=known, space=space, start=start, end=end)


class CardIdleTest(unittest.TestCase):
    def total(self, report, cause):
        return report["causes"][cause]["total_ms"]

    def test_causes_partition_the_idle_time(self):
        rows = [read("a", 0, 0, 0, 1000), read("b", 2000, 3000, 5000, 6000)]
        report = card_idle(rows, [(0, 1000), (5000, 6000)], 0, 9000)
        self.assertEqual(report["idle"]["total_ms"], 7)
        self.assertEqual({key: row["total_ms"] for key, row in report["causes"].items()},
                         {"read ready": 2, "no free space": 1, "address not known": 1,
                          "nothing left to read": 3})
        self.assertEqual(report["longest_ready_ms"], [("b", 2)])

    def test_a_later_read_in_line_may_be_the_ready_one(self):
        rows = [read("first", 4000, 0, 4000, 5000), read("second", 1000, 0, 5000, 6000)]
        report = card_idle(rows, [(4000, 5000), (5000, 6000)], 0, 6000)
        self.assertEqual(self.total(report, "read ready"), 3)
        self.assertEqual(report["longest_ready_ms"], [("second", 3)])

    def program(self, **fields):
        jobs = [dict(id="think", resource="CPU", work_us=5000, after=()),
                dict(id="table", resource="SD", sd_class="x", bytes=512, starts=1, after=("think",), **fields)]
        edges, lanes = {}, []
        sd = lambda key: CardPrice(rate_MBps=51.2, fixed_us=0, jump_us=0)
        end, _, _ = run_program(jobs, None, sd_price=sd, edges=edges, intervals=lanes)
        busy = [(lo, hi) for lane, lo, hi in lanes if lane == "SD"]
        return jobs, edges, busy, end

    def test_undescribed_program_read_is_never_called_a_fault(self):
        jobs, edges, busy, end = self.program()
        report = card_idle(program_reads(jobs, edges, 0), busy, 0, end)
        self.assertEqual(self.total(report, "read ready"), 0)
        self.assertEqual(self.total(report, "address not known"), 5)

    def test_read_held_back_by_the_program_is_flagged(self):
        jobs, edges, busy, end = self.program(known_after=(), space_after=())
        report = card_idle(program_reads(jobs, edges, 0), busy, 0, end)
        self.assertEqual(self.total(report, "read ready"), 5)
        self.assertEqual(report["longest_ready_ms"][0][0], "table")
        jobs, edges, busy, end = self.program(certain_read="rows")
        ahead = dict(certain_reads=[dict(id="rows")], cart_reservations=[dict(owner="rows", after="think")])
        report = card_idle(program_reads(jobs, edges, 0, ahead), busy, 0, end)
        self.assertEqual(self.total(report, "no free space"), 5)


if __name__ == "__main__":
    unittest.main()
