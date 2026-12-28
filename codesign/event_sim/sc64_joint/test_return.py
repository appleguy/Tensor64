"""Small synthetic handoff and edge observations for the SD pin-study reader."""
import unittest
from .return_study import clock_stops, edge_window, handoff_samples, parse, phase25


class ReturnTest(unittest.TestCase):
    def setUp(self):
        self.lines = [
            f"DATRETURN,{i},4,0,0,0,80020002,2,0,0,1,2,1,0" for i in range(16)
        ] + ["DATRETURN_OK"]

    def test_rejected_sticky_fault_can_have_writes(self):
        self.lines[0] = "DATRETURN,0,4,0,12338,0,d0010002,1,0,1280,1,2,1,500"
        r = parse("\n".join(self.lines), 4)[0]
        self.assertEqual((r["head"], r["ps"], r["bad_total"]), (1, 20338, 1280))
        self.lines[0] = self.lines[0].replace(",1,0,1280,", ",1,1,1280,")
        with self.assertRaises(ValueError):
            parse("\n".join(self.lines), 4)

    def test_does_not_accept_incomplete_or_wrong_arms(self):
        for text, mode in [("\n".join(self.lines[:-1]), 4), ("\n".join(self.lines), 0),
                           ("\n".join(self.lines + ["%Error: fail"]), 4)]:
            with self.assertRaises(ValueError):
                parse(text, mode)

    def test_missing_edges(self):
        with self.assertRaises(ValueError):
            edge_window("DATAEDGE," + ",".join(["0"]*19), parse("\n".join(self.lines), 4))

    def test_clock_changes_and_mcu_handoff(self):
        rows = [dict(case=1, mode=2)]
        clocks = "DATCLOCK,1,0,2\nDATCLOCK,1,0,3"
        self.assertEqual(len(clock_stops(clocks, rows)), 2)
        with self.assertRaises(ValueError):
            clock_stops(clocks.replace(",0,3", ",2,3"), rows)
        phases = "\n".join(f"PHASE,{i},2,40,{30 if i % 3 == 0 else 20}" for i in range(192))
        self.assertEqual(len(handoff_samples(phases)), 192)
        for corrupt in (phases.replace(",20", ",30", 1), phases.replace(",30", ",20", 1)):
            with self.assertRaises(ValueError):
                handoff_samples(corrupt)

    def test_direct_clock_and_sample(self):
        grid = [0, 6000, 11999, 12001, 12338, 21999, 22001, 11338]
        rows = [dict(gap=4 if i < 8 else 0, extra_ps=grid[i % 8],
                     split_ps=1000 if i % 8 == 7 else 0) for i in range(16)]
        text = "\n".join(f"PHASE,{i},2,40,30" for i in range(16))
        for age in (20, 30):
            self.assertEqual(phase25(text.replace(",30", ","+str(age)), rows, {"data": [1]}), age)
        for malformed in (text.replace(",30", ",20", 1), text.replace(",40", ",20"),
                          text.replace("PHASE,2,", "PHASE,3,")):
            with self.assertRaises(ValueError):
                phase25(malformed, rows, {"data": [1]})
        rows[2]["extra_ps"] -= 1
        with self.assertRaises(ValueError):
            phase25(text, rows, {"data": [1]})
