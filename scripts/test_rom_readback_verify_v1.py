import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import rom_readback_verify_v1 as verifier


def sha(data):
    return hashlib.sha256(data).hexdigest()


class ReadbackTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.rom, self.dump, self.manifest = root / "rom", root / "dump", root / "manifest.json"
        self.data = b"first-segment" + b"second-segment"
        self.rom.write_bytes(self.data)
        self.dump.write_bytes(self.data)
        self.spec = {"rom_bytes": len(self.data), "rom_sha256": sha(self.data), "segments": [
            {"name": "first", "offset": 0, "length": 13, "sha256": sha(self.data[:13])},
            {"name": "second", "offset": 13, "length": len(self.data) - 13, "sha256": sha(self.data[13:])},
        ]}
        self.save_manifest()

    def save_manifest(self):
        self.manifest.write_text(json.dumps(self.spec), encoding="utf-8")

    def run_dry(self):
        with mock.patch.object(verifier.sc64_lock, "sc64_session", side_effect=AssertionError("device session opened")), \
             mock.patch.object(verifier.subprocess, "run", side_effect=AssertionError("device command run")), \
             contextlib.redirect_stdout(io.StringIO()) as out, contextlib.redirect_stderr(io.StringIO()) as err:
            code = verifier.main([str(self.manifest), str(self.rom), "--dry-run", "--readback", str(self.dump)])
        return code, out.getvalue(), err.getvalue()

    def test_dry_run_success_without_device(self):
        code, out, _ = self.run_dry()
        self.assertEqual(code, 0)
        self.assertEqual([s["name"] for s in json.loads(out)["segments"]], ["first", "second"])

    def test_corrupted_segment_and_short_read_fail(self):
        self.dump.write_bytes(self.data[:15] + b"X" + self.data[16:])
        self.assertEqual(self.run_dry()[0], 1)
        self.dump.write_bytes(self.data[:-1])
        code, _, err = self.run_dry()
        self.assertEqual(code, 1)
        self.assertIn("wrong length", err)

    def test_segment_pin_and_manifest_coverage_fail_before_device(self):
        self.spec["segments"][1]["sha256"] = "0" * 64
        self.save_manifest()
        code, _, err = self.run_dry()
        self.assertEqual(code, 1)
        self.assertIn("segment second", err)
        self.spec["segments"][1]["offset"] += 1
        self.save_manifest()
        self.assertEqual(self.run_dry()[0], 1)

    def test_local_rom_pin_checked_before_hardware_session(self):
        self.rom.write_bytes(b"x" * len(self.data))
        with mock.patch.object(verifier.sc64_lock, "sc64_session", side_effect=AssertionError("device opened")), \
             contextlib.redirect_stderr(io.StringIO()):
            code = verifier.main([str(self.manifest), str(self.rom), "--readback-output", str(self.dump.parent / "new")])
        self.assertEqual(code, 1)

    def test_missing_lock_even_if_environment_marker_is_set(self):
        with mock.patch.dict(os.environ, {"T64_SC64_LOCK_HELD": "1", "T64_SC64_SESSION_ACTIVE": str(os.getpid())}), \
             mock.patch.object(verifier.subprocess, "run", side_effect=AssertionError("device command run")):
            with self.assertRaises(verifier.sc64_lock.SC64LockError):
                verifier.dump_cartridge(None, len(self.data), self.dump.parent / "new")

    def test_mock_transport_inside_session_and_output(self):
        fake_session = mock.Mock(port="/dev/mock")
        fake_session.lock_fp.closed = False

        @contextlib.contextmanager
        def session(*args, **kwargs):
            with mock.patch.object(verifier.sc64_lock, "_active_session_obj", fake_session), \
                 mock.patch.object(verifier.sc64_lock, "_active_session_depth", 1):
                yield fake_session

        for index, (payload, expected) in enumerate(((self.data, 0),
                                                     (self.data[:15] + b"X" + self.data[16:], 1),
                                                     (self.data[:-1], 1))):
            def dump(cmd, **kwargs):
                self.assertEqual(cmd[-4:-1], ["dump", "0x00000000", hex(len(self.data))])
                Path(cmd[-1]).write_bytes(payload)

            with mock.patch.object(verifier.sc64_lock, "sc64_session", session), \
                 mock.patch.object(verifier.subprocess, "run", side_effect=dump), \
                 contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(verifier.main([str(self.manifest), str(self.rom), "--readback-output", str(self.dump.parent / f"new{index}")]), expected)

    def test_whole_rom_manifest_and_existing_output(self):
        del self.spec["segments"]
        self.save_manifest()
        self.assertEqual(self.run_dry()[0], 0)
        with mock.patch.object(verifier.sc64_lock, "sc64_session", side_effect=AssertionError("device opened")), \
             contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(verifier.main([str(self.manifest), str(self.rom), "--readback-output", str(self.dump)]), 1)


if __name__ == "__main__":
    unittest.main()
