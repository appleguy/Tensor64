#!/usr/bin/env python3
"""New read-only physical SD capture must carry explicit geometry proof."""
import unittest

from extract_hardware_telemetry import DONE, parse_payload
from test_sd_probe_capture_schema22 import fixture as old_fixture


def new_fixture(*, missing_geometry=False, missing_integrity=False):
    base = old_fixture().decode().splitlines()
    base[0] = "META,schema=23,kind=sd_engram_probe,ticks_per_second=46875000"
    if not missing_geometry:
        base.append("STATUS,sd_geometry,validated")
        base.append("T64BENCH,SD_GEOMETRY,layout=1,start_lba=2048,last_lba=999999,declared_sectors=997952")
    if not missing_integrity:
        base.append("STATUS,sd_repeat_read,passed")
    return ("\n".join(base) + "\n").encode()


class NewSDCaptureTests(unittest.TestCase):
    def test_complete_accepted(self):
        text, schema = parse_payload(new_fixture(), DONE)
        self.assertEqual(schema, 23)
        self.assertIn("sd_geometry,validated", text)

    def test_geometry_required(self):
        with self.assertRaisesRegex(ValueError, "geometry"):
            parse_payload(new_fixture(missing_geometry=True), DONE)

    def test_byte_read_replay_required(self):
        with self.assertRaisesRegex(ValueError, "repeat-read"):
            parse_payload(new_fixture(missing_integrity=True), DONE)


if __name__ == "__main__":
    unittest.main()
