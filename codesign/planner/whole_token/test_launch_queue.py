"""Hand-worked windows for launch_queue.py."""
import unittest

from launch_queue import replay


def row(rsp, free=0., wait=0., beside=0., after=0., rooms=4):
    return dict(rsp=rsp, free=free, wait=wait, beside=beside, after=after, rooms=rooms)


class Queue(unittest.TestCase):
    def test_work_after_the_halt_stops_the_rsp(self):
        out = replay([row(100), row(100, free=10, wait=20)], gap=1)  # the gap is a floor, not an extra
        self.assertEqual((out["end"], out["cpu"], out["idle"], out["late"]), (220, 30, 20, 1))

    def test_the_same_work_ahead_leaves_only_the_start(self):
        out = replay([row(100), row(100, free=30)], gap=1)
        self.assertEqual((out["end"], out["cpu"], out["idle"], out["late"]), (201, 30, 1, 0))

    def test_a_busy_cpu_starts_late_but_the_rsp_can_start_itself(self):
        # Results of launch 0 take 150 us while launch 1 runs: the CPU sees halt 1 at 251 us.
        rows = [row(100), row(100), row(100, free=5), row(100, free=5, beside=0.)]
        rows[2]["beside"] = 150.
        by_cpu, alone = (replay(rows, depth=1, start=start, gap=1) for start in ("cpu", "alone"))
        self.assertEqual(by_cpu["idle_before"][2], 256 - 201)
        self.assertEqual(alone["idle_before"][2], 1)
        self.assertEqual(by_cpu["cpu"], alone["cpu"])

    def test_full_return_buffers_hold_the_next_start(self):
        rows = [row(10), row(10, rooms=1, after=50), row(10, rooms=1)]
        self.assertEqual(replay(rows, start="alone", gap=1)["idle_before"][1], 50)

    def test_each_start_can_cost_cpu_time(self):
        out = replay([row(100), row(100, free=10), row(100, free=10)], start="alone", gap=4, cost=5)
        self.assertEqual((out["cpu"], out["idle"]), (30, 8))

    def test_looking_between_pieces_starts_the_waiting_launch(self):
        rows = [row(100), row(100), row(100, free=5), row(100)]
        rows[2]["beside"] = 150.
        out = replay(rows, gap=1, look=(10, 1))
        # Results run from 106; looks every 11 us; the RSP halts at 201 and the look at 205 finds it.
        self.assertEqual((out["idle_before"][2], out["looks"]), (4, 9))
        self.assertEqual(out["cpu"], 5 + 150 + 9)

    def test_one_waiting_launch_is_the_limit_however_it_starts(self):
        rows = [row(100)] + [row(100, free=10) for _ in range(3)]
        rows[3]["free"] = 130.
        one, two = (replay(rows, depth=depth, start="alone", gap=1)["idle_before"] for depth in (1, 2))
        # Depth 1 may prepare launch 3 once the RSP takes launch 2, at 201: ready at 331. Depth 2 from 100: ready at 230.
        self.assertEqual((one[3], two[3]), (331 - 302, 1))

    def test_handing_over_a_launch_takes_cpu_time(self):
        out = replay([row(100), row(100, free=10, wait=20)], gap=1, write=2)
        self.assertEqual((out["end"], out["cpu"]), (222, 32))

    def test_names_of_starts_are_checked(self):
        with self.assertRaises(ValueError):
            replay([row(1)], start="magic")


if __name__ == "__main__":
    unittest.main()
