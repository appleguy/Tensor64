#!/usr/bin/env python3
"""Schema-22 evidence must reject missing modes, failed reads and bad tails."""
import unittest

from extract_hardware_telemetry import DONE, parse_payload


PROFILES = (
    "RDRAM_RND_512B", "RDRAM_RND_1KB", "RDRAM_RND_2KB",
    "RDRAM_RND_4KB", "RDRAM_SEQ_512B", "TOP2_ENGRAM_SIM_512B",
)


def fixture(*, failures=0, omit=None, broken_tail=False):
    rows = ["META,schema=22,kind=sd_engram_probe,ticks_per_second=46875000"]
    for name in PROFILES:
        if name == omit:
            continue
        p95 = 7 if broken_tail else 95
        rows.append(
            f"T64BENCH,SD_ENGRAM_STAT,test={name},sectors=1,bytes=512,"
            f"trials=1000,successes={1000-failures},failures={failures},"
            "min_ticks=1,avg_ticks=50,med_ticks=50,p90_ticks=90,"
            f"p95_ticks={p95},p99_ticks=99,max_ticks=100"
        )
    rows.extend([
        "T64BENCH,SD_ENGRAM_PROBES_DONE,1",
        "STATUS,sd_engram_probe,passed",
    ])
    return ("\n".join(rows) + "\n").encode()


class SDProbeSchemaTests(unittest.TestCase):
    def test_complete_schema22_accepted(self):
        text, schema = parse_payload(fixture(), DONE)
        self.assertEqual(schema, 22)
        self.assertIn("RDRAM_RND_4KB", text)

    def test_failed_read_rejected_despite_passed_status(self):
        with self.assertRaisesRegex(ValueError, "incomplete or failed"):
            parse_payload(fixture(failures=1), DONE)

    def test_missing_profile_rejected(self):
        with self.assertRaisesRegex(ValueError, "missing SD profiles"):
            parse_payload(fixture(omit="RDRAM_SEQ_512B"), DONE)

    def test_corrupt_percentiles_rejected(self):
        with self.assertRaisesRegex(ValueError, "ordering"):
            parse_payload(fixture(broken_tail=True), DONE)


if __name__ == "__main__":
    unittest.main()
