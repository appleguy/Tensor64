"""Synthetic checks for a single physical-interface replay result."""
import unittest

from .row_report import parse, SECTORS, WRITE_WORDS


def sample():
    lines = []
    for i, sectors in enumerate(SECTORS):
        t = 200 + i * 100
        row = [40, 1, 1, i, sectors, t, t+1, t+60, t+1, t+60, t+67, t+67, t+67,
               sectors * 256, 12, 4, t+70, t+71, t+81, t+80, t+82, t+83, 0]
        lines.append("SDTAIL," + ",".join(map(str, row)))
    lines.extend([
        f"ROW_STATS,33554432,0,0,4999,90,55,35,90,0,6,3344000,{WRITE_WORDS},235008,72000,40,0,2",
        "MIX_CASE,1,100,5,1,5000", "MIX_DENSE,5,4500,114,50,0",
        "SDCHECK,1,1,33,0,3342336,0,2,66,33,0,2149646369", "SDTAIL_DONE,33,5210",
    ])
    return "\n".join(lines)


class RowTest(unittest.TestCase):
    def test_command_accounting(self):
        row = parse(sample(), 450, "separate", "stock")
        self.assertEqual(row["elapsed_ms"], 0.05)
        self.assertEqual(row["sd_retire_clocks"], 3383)
        self.assertEqual(row["worst_write_to_status"], 16)

    def test_no_time_for_failed_data(self):
        failure = "%Fatal: Assertion failed in tb_chip.mx_fragment: incorrect AD data on band 0 part 0"
        row = parse(failure, 450, "separate", "wide")
        self.assertNotIn("elapsed_ms", row)
        self.assertFalse(row["correct"])

    def test_mislabeled_and_truncated(self):
        for log, place, policy in (
            (sample(), "same", "stock"), (sample(), "separate", "park"),
            (sample().split("\n", 1)[1], "separate", "stock"),
            (sample().replace("SDTAIL_DONE", "MISSING"), "separate", "stock"),
            (sample().replace("3342336,0", "3342336,1"), "separate", "stock"),
        ):
            with self.assertRaises(ValueError):
                parse(log, 450, place, policy)
