"""Contract tests for the Neural Life buffered stage-trace parser."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import life_stage_trace as lst  # noqa: E402


def _synthetic(frames=4, first=9, bands=2, ticks=10_000):
    lines = [f"PAD,{i}" for i in range(8)]
    lines.append(
        f"STG_META,ticks_hz={lst.TICKS_HZ},frames={frames},bands={bands},"
        f"first_frame={first}")
    clock = 1_000_000
    for i in range(frames):
        frame = first + i
        t = clock
        for stage in lst.STAGES:
            end = t + ticks
            lines.append(f"STG,{frame},{stage},{t},{end}")
            t = end
        clock = t + 50_000
    return lines


class StageTraceTests(unittest.TestCase):
    def test_parses_and_summarizes(self):
        text = "\n".join(_synthetic()) + "\nunrelated line\nSAVE_DMA_COMPLETE,DONE\n"
        trace = lst.parse_log(text)
        self.assertEqual(trace.frames, 4)
        self.assertEqual(sorted(trace.records), [9, 10, 11, 12])
        self.assertTrue(trace.save_complete)
        stats = trace.summary_stats()
        expected_ms = 10_000 * 1000 / lst.TICKS_HZ
        for stage in lst.STAGES:
            self.assertAlmostEqual(stats["stages"][stage]["median_ms"], expected_ms)
            self.assertAlmostEqual(stats["stages"][stage]["mean_ms"], expected_ms)
        band0 = trace.band_stats()[0]
        self.assertIn("texture", band0)

    def test_rejects_duplicate_and_missing(self):
        lines = _synthetic()
        # Duplicate a stage row (first STG line).
        dup = lines + [lines[9]]
        with self.assertRaises(lst.StageTraceError):
            lst.parse_log("\n".join(dup))
        # Missing a frame.
        missing = [l for l in lines if not l.startswith("STG,9,")]
        with self.assertRaises(lst.StageTraceError):
            lst.parse_log("\n".join(missing))

    def test_rejects_noncontiguous(self):
        lines = _synthetic()
        idx = next(i for i, l in enumerate(lines)
                   if l.startswith("STG,9,fine,"))
        parts = lines[idx].split(",")
        parts[3] = str(int(parts[3]) + 1)
        lines[idx] = ",".join(parts)
        with self.assertRaises(lst.StageTraceError):
            lst.parse_log("\n".join(lines))


if __name__ == "__main__":
    unittest.main()
