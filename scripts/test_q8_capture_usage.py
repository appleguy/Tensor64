"""Synthetic transaction receipts, with no console imports."""
import unittest

from scripts.q8_capture_usage import summarize


def row(start, end, action="capture", fail=None):
    return dict(started_utc=f"2026-12-27T09:20:{start:02d}+00:00",
                updated_utc=f"2026-12-27T09:20:{end:02d}+00:00",
                evidence="physical-attempt" if fail else "physical-capture",
                action=action, phase=fail or "done", target="idle" if action == "restore" else "test",
                status="failed" if fail else "complete")


class Usage(unittest.TestCase):
    def test_duplicate_and_overlapping_receipts(self):
        result = summarize([row(30, 37), row(0, 10), row(5, 15, "restore"),
                            row(21, 22, fail="lock"), row(0, 10)])
        m = result["metrics"]
        self.assertEqual(m["receipts"], 4)
        self.assertEqual(m["completed_captures"], 2)
        self.assertEqual(m["completed_restorations"], 1)
        self.assertEqual(result["failed_by_phase"], {"lock": 1})
        self.assertEqual(m["longest_unobserved_seconds"], 8)
        self.assertEqual(m["all_runner_seconds"], 23)
        self.assertEqual(m["completed_runner_seconds"], 22)
        self.assertEqual(m["median_capture_spacing_seconds"], 30)
        self.assertEqual(result["start_pacific"], "2026-12-27T01:20:00-08:00")

    def test_incomplete_or_contradictory(self):
        for rows in ([], [row(4, 3)], [row(0, 5), row(0, 6)],
                     [dict(row(0, 5), status="pending")]):
            with self.assertRaises(ValueError):
                summarize(rows)
