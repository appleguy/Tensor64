import json
import unittest

import plan
from solve_reply import solve
from test_places import MACHINE, small
from test_window import built  # noqa: F401  (same made-up machine)


class SolveReply(unittest.TestCase):
    def test_a_whole_reply_from_one_file(self):
        price = dict(source="t", sd_clock_mhz=100, pi=dict(default=dict(rate_MBps=50., fixed_us=20., handover_us=0., irq_us=None, cpu_us=0.)),
                     sd=dict(default=dict(rate_MBps=40., fixed_us=300., jump_us=100., cpu_us=0.)))
        priced = dict(work=small(), machine={**MACHINE, "build_prices": dict(t=price)}, build="t", prompt_positions=3, words=3, start="cold")
        found = solve(json.loads(json.dumps(priced)), minutes=.03, link_minutes=.2, workers=2, seconds=2, sizes=(20, 60), log=lambda line: None)
        self.assertEqual(len(found["words_ms"]), 3)
        self.assertGreaterEqual(found["gap_ms"], -1e-6)
        self.assertEqual(max(row["end"] for row in found["jobs"].values()), found["finish"])
        self.assertTrue(found["coverage"] and found["link"] and found["buffers"])
        for row in found["buffers"].values():
            self.assertLess(row["start"], row["end"])
            self.assertTrue(row["bytes"] > 0 and all(found["jobs"][name]["end"] <= row["end"] for name in row["readers"]))
        for space, most in (("cartridge", found["plan"][1]),):      # Never more pages in use than the plan has.
            rows = [row for row in found["buffers"].values() if row["space"] == space]
            self.assertTrue(all(sum(other["start"] <= row["start"] < other["end"] for other in rows) <= most for row in rows))
        for rows in found["options"].values():
            self.assertEqual(sum(row["chosen"] for row in rows.values()), 1)
        again = solve(json.loads(json.dumps(priced)), minutes=.01, link_minutes=.05, workers=2, seconds=1, sizes=(20,), log=lambda line: None,
                      begin=[json.loads(json.dumps(found["plan"]))])
        self.assertEqual(again["model"], found["model"])


if __name__ == "__main__":
    unittest.main()
