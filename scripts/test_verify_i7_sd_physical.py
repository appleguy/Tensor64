#!/usr/bin/env python3
"""Host-only physical capture attribution tests, no device access."""
from pathlib import Path
import importlib.util
import json
import tempfile
import unittest

MOD = Path(__file__).with_name("verify_i7_sd_physical.py")
spec = importlib.util.spec_from_file_location("verify_i7_sd_physical", MOD)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

EXPECTED = {"rom_build_id": "t64rom1:0123456789abcdef01234567",
            "rom_sha256": "a" * 64}


def valid_fixture(folder: Path):
    rows = [
        "META,rom_build_id=" + EXPECTED["rom_build_id"],
        "META,schema=23,kind=sd_engram_probe,ticks_per_second=46875000",
        "STATUS,sd_geometry,validated",
        "STATUS,sd_repeat_read,passed",
    ]
    for name in sorted(module.REQUIRED_PROFILES):
        rows.append(
            f"T64BENCH,SD_ENGRAM_STAT,test={name},trials=1000,"
            "successes=1000,failures=0,p50_us=80,p95_us=120,"
            "p99_us=140,min_ticks=2100,max_ticks=9500"
        )
    rows.extend(["STATUS,sd_engram_probe,passed",
                 "T64BENCH,SD_ENGRAM_PROBES_DONE,1"])
    (folder / "telemetry.txt").write_text("\n".join(rows) + "\n")
    (folder / "capture.json").write_text(json.dumps({
        "rom_sha256": EXPECTED["rom_sha256"],
        "telemetry_validation": "validated-complete",
        "rom_telemetry_association": {
            "verified": True,
            "rom_build_id": EXPECTED["rom_build_id"],
        },
    }))


class PhysicalAttributionTests(unittest.TestCase):
    def test_verified_capture_acceptance(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            valid_fixture(folder)
            result = module.accept_capture(folder, EXPECTED)
            self.assertEqual(result["physical_profile_count"], 6)
            self.assertEqual(result["classification"],
                             "PHYSICAL_SC64_VERIFIED_BUILD_ID_READ_ONLY_SD")

    def test_stale_guest_rejected_even_when_telemetry_says_complete(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            valid_fixture(folder)
            m = json.loads((folder / "capture.json").read_text())
            m["rom_telemetry_association"]["verified"] = False
            (folder / "capture.json").write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError, "NOT verified"):
                module.accept_capture(folder, EXPECTED)

    def test_build_id_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            valid_fixture(folder)
            m = json.loads((folder / "capture.json").read_text())
            m["rom_telemetry_association"]["rom_build_id"] = (
                "t64rom1:ffffffffffffffffffffffff")
            (folder / "capture.json").write_text(json.dumps(m))
            with self.assertRaisesRegex(ValueError, "NOT verified"):
                module.accept_capture(folder, EXPECTED)

    def test_failed_guest_probes_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            valid_fixture(folder)
            text = (folder / "telemetry.txt").read_text().replace(
                "STATUS,sd_engram_probe,passed", "STATUS,sd_engram_probe,failed")
            (folder / "telemetry.txt").write_text(text)
            with self.assertRaisesRegex(ValueError, "incomplete"):
                module.accept_capture(folder, EXPECTED)

    def test_missing_or_failing_sector_profile_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root)
            valid_fixture(folder)
            text = (folder / "telemetry.txt").read_text().replace(
                "failures=0", "failures=1", 1)
            (folder / "telemetry.txt").write_text(text)
            with self.assertRaisesRegex(ValueError, "Unsuccessful"):
                module.accept_capture(folder, EXPECTED)


if __name__ == "__main__":
    unittest.main()
