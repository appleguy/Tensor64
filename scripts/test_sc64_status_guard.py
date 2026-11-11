import contextlib
import hashlib
import io
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import sc64_lock
import sc64_live


class StatusGuardTest(unittest.TestCase):
    def test_marker_boundary_and_missing(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(sc64_lock, 'PARK_SHA256', Path(d) / 'absent'), mock.patch.dict(os.environ, {}, clear=True):
            rom = Path(d) / 'rom.z64'
            rom.write_bytes(b'x' * (1024 * 1024 - 4) + b'T64STATUS1')
            sc64_lock.require_rom_status(rom)
            rom.write_bytes(b'no status')
            with self.assertRaises(sc64_lock.SC64LockError):
                sc64_lock.require_rom_status(rom)

    def test_park_digest_and_logged_override(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {}, clear=True):
            rom, pin = Path(d) / 'rom.z64', Path(d) / 'park.sha256'
            rom.write_bytes(b'park')
            pin.write_text(hashlib.sha256(b'park').hexdigest())
            with mock.patch.object(sc64_lock, 'PARK_SHA256', pin):
                sc64_lock.require_rom_status(rom)
                rom.write_bytes(b'other')
                with self.assertRaises(sc64_lock.SC64LockError): sc64_lock.require_rom_status(rom)
                with mock.patch.dict(os.environ, {'T64_ALLOW_NO_STATUS': '1'}), contextlib.redirect_stderr(io.StringIO()) as log:
                    sc64_lock.require_rom_status(rom)
                self.assertIn('T64_ALLOW_NO_STATUS=1', log.getvalue())
                self.assertIn(hashlib.sha256(b'other').hexdigest(), log.getvalue())

    def test_shared_upload_guard_runs_before_deployer(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(sc64_lock, 'PARK_SHA256', Path(d) / 'missing'), mock.patch.dict(os.environ, {}, clear=True):
            rom = Path(d) / 'rom.z64'
            rom.write_bytes(b'unmarked')
            with mock.patch.object(sc64_live, 'repo_run') as run:
                with self.assertRaises(sc64_lock.SC64LockError):
                    sc64_live.deployer_cmd('port', ['upload', '--no-shadow', str(rom)])
                run.assert_not_called()
                rom.write_bytes(b'T64STATUS1')
                run.return_value = subprocess.CompletedProcess([], 0)
                sc64_live.deployer_cmd('port', ['upload', '--no-shadow', str(rom)])
                run.assert_called_once()


if __name__ == '__main__':
    unittest.main()
