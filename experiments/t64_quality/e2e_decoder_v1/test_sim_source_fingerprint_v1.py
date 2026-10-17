from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

from experiments.t64_quality.e2e_decoder_v1.sim_source_fingerprint_v1 import (
    SIM_DEPS, digest_files, sim_source_sha256, validate_fixture_source,
)
from experiments.t64_quality.e2e_decoder_v1.verify_e2e_physical_sram_v1 import verify


class TestSimulatorSourceFingerprint(unittest.TestCase):
    def test_uses_all_guard_dependencies_and_is_stable(self):
        self.assertEqual(len(SIM_DEPS), 3)
        self.assertTrue(all(path.is_file() for path in SIM_DEPS))
        first = sim_source_sha256()
        self.assertEqual(len(first), 64)
        self.assertEqual(first, sim_source_sha256())

    def test_digest_binds_paths_and_file_bytes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            one = root / "one.py"
            two = root / "two.py"
            one.write_text("a = 1\n")
            two.write_text("b = 2\n")
            before = digest_files(root, [one, two])
            two.write_text("b = 3\n")
            self.assertNotEqual(before, digest_files(root, [one, two]))

    def test_missing_or_stale_fingerprint_requires_explicit_escape(self):
        current = sim_source_sha256()
        with self.assertRaisesRegex(ValueError, "missing sim_source_sha256"):
            validate_fixture_source(None)
        with self.assertRaisesRegex(ValueError, "source mismatch"):
            validate_fixture_source("0" * 64)

        missing = validate_fixture_source(None, allow_legacy_fixture=True)
        stale = validate_fixture_source("0" * 64, allow_legacy_fixture=True)
        self.assertEqual(missing["status"], "legacy_allowed_missing")
        self.assertEqual(stale["status"], "legacy_allowed_mismatch")
        self.assertEqual(missing["current_sha256"], current)
        self.assertEqual(json.loads(json.dumps(stale))["fixture_sha256"], "0" * 64)

    def test_matching_fingerprint_is_reported_as_verified(self):
        current = sim_source_sha256()
        self.assertEqual(validate_fixture_source(current)["status"], "verified")

    def test_verifier_rejects_missing_or_stale_fingerprint_before_other_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            expected = Path(td) / "expected.json"
            for value, message in (({}, "missing sim_source_sha256"),
                                   ({"sim_source_sha256": "0" * 64}, "source mismatch")):
                expected.write_text(json.dumps(value))
                with self.assertRaisesRegex(ValueError, message):
                    verify(Path("missing.sav"), Path("missing.z64"), Path("missing-manifest.json"),
                           None, expected)

            expected.write_text(json.dumps({"sim_source_sha256": None}))
            with self.assertRaises(FileNotFoundError):
                verify(Path("missing.sav"), Path("missing.z64"), Path("missing-manifest.json"),
                       None, expected, allow_legacy_fixture=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)
