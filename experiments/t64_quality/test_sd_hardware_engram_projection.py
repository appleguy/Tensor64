"""Host-only tests for strict attributable physical SD/host replay projection."""
import json
from pathlib import Path
import tempfile
import unittest

from experiments.t64_quality.sd_hardware_engram_projection import (
    EXPECTED_ROM_ID, EXPECTED_ROM_SHA256, EXPECTED_PROFILES,
    read_physical_capture, project_sd_cost,
)


def write_capture(folder: Path):
    (folder / "capture.json").write_text(json.dumps({
        "rom_telemetry_association": {
            "status": "verified",
            "verified": True,
            "method": "embedded-rom-build-id-v1",
            "rom_build_id": EXPECTED_ROM_ID,
        },
        "rom_sha256": EXPECTED_ROM_SHA256,
        "save_size": 32768,
        "telemetry_validation": "validated-complete",
        "save_sha256": "0" * 64,
        "telemetry_sha256": "1" * 64,
        "captured_at": "2026-10-11T16:28:21-07:00",
    }))
    rows = [
        f"META,rom_build_id={EXPECTED_ROM_ID}",
        "META,schema=23,kind=sd_engram_probe,ticks_per_second=46875000",
        "T64BENCH,SD_GEOMETRY,layout=1,start_lba=2048,last_lba=250347519,declared_sectors=250345472",
        "STATUS,sd_geometry,validated",
        "STATUS,sd_repeat_read,passed",
    ]
    for name in sorted(EXPECTED_PROFILES):
        rows.append(f"T64BENCH,SD_ENGRAM_STAT,test={name},sectors=1,bytes=512,"
                    "trials=1000,successes=1000,failures=0,"
                    "min_ticks=20000,avg_ticks=37500,med_ticks=37000,"
                    "p95_ticks=39200,p99_ticks=39500,max_ticks=50000,"
                    "p50_us=789,p95_us=836,p99_us=843")
    rows += ["STATUS,sd_engram_probe,passed", "T64BENCH,SD_ENGRAM_PROBES_DONE,1"]
    (folder / "telemetry.txt").write_text("\n".join(rows) + "\n")


def replay_stub():
    return {
        "classification": "HOST_TOKEN_TRACE_REPLAY_NO_PHYSICAL_SD_OR_MODEL_QUALITY",
        "pi_only_floor_ms_per_token_shared_top2": 771.84641068,
        "results": {
            "toy": {
                "256": {"mean_reads_per_token": 2, "p99_reads_per_token": 2},
                "prefilter_128KiB_cache256": {
                    "mean_reads_per_token": 0.5, "p99_reads_per_token": 2},
                "one_read_prefer_bigram": {
                    "mean_reads_per_token": 0.25, "p99_reads_per_token": 1,
                    "matched_record_retention_fraction": 0.9},
                "one_read_prefer_trigram": {
                    "mean_reads_per_token": 0.3, "p99_reads_per_token": 1,
                    "matched_record_retention_fraction": 0.8},
            },
        },
    }


class ProjectionTests(unittest.TestCase):
    def test_strict_success_and_conditional_cost(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            write_capture(p)
            physical = read_physical_capture(p)
            self.assertEqual(physical["sample_count_per_profile"], 1000)
            report = project_sd_cost(physical, replay_stub())
            rate = report["model"]["toy"]["bloom128KiB_lru256"]
            self.assertAlmostEqual(rate["conditional_serial_sd_mean_ms_per_token"], 0.4)
            self.assertAlmostEqual(rate["conditional_serial_pi_plus_sd_mean_ms_per_token"],
                                   772.24641068)
            self.assertEqual(report["model"]["toy"]["bloom128KiB_one_read_bigram_first"]
                             ["stored_key_match_retention"], 0.9)

    def test_unverified_rom_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); write_capture(p)
            meta = json.loads((p / "capture.json").read_text())
            meta["rom_telemetry_association"]["rom_build_id"] = "t64rom1:" + "0"*24
            (p / "capture.json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "not attributable"):
                read_physical_capture(p)

    def test_sd_geometry_or_command_failure_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); write_capture(p)
            t = (p / "telemetry.txt").read_text()
            (p / "telemetry.txt").write_text(t.replace(
                "start_lba=2048", "start_lba=8193"))
            with self.assertRaisesRegex(ValueError, "partition range"):
                read_physical_capture(p)
            (p / "telemetry.txt").write_text(t.replace(
                "failures=0", "failures=1", 1))
            with self.assertRaisesRegex(ValueError, "failed SD observations"):
                read_physical_capture(p)

    def test_broken_stats_and_cache_source_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d); write_capture(p)
            t = (p / "telemetry.txt").read_text()
            (p / "telemetry.txt").write_text(t.replace(
                "p99_ticks=39500", "p99_ticks=20000", 1))
            with self.assertRaisesRegex(ValueError, "invalid timed"):
                read_physical_capture(p)
            (p / "telemetry.txt").write_text(t)
            x = replay_stub()
            x["classification"] = "SYNTHETIC"
            with self.assertRaisesRegex(ValueError, "unrecognized"):
                project_sd_cost(read_physical_capture(p), x)


if __name__ == "__main__":
    unittest.main()
