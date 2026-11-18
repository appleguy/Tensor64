import contextlib
import hashlib
import io
import importlib
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

import sc64_lock
import sc64_live
from t64_test_support import released_hold_env

# Hardware-free tests simulate an already-released console; keep the host's hold untouched.
RELEASED_HOLD = released_hold_env()


class StatusGuardTest(unittest.TestCase):
    def test_graphics_w7_and_synthetic_direct_uploads_reject_early(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, RELEASED_HOLD, clear=True):
            root = Path(d).resolve()
            rom = root / 'unmarked.z64'
            rom.write_bytes(b'unmarked')
            runner = importlib.import_module('run_w7_overlap_v1_physical')
            with mock.patch.object(sys, 'argv', ['runner', '--rom', 'a', '--build', str(root), '--output', str(root / 'out')]), \
                 mock.patch.object(runner.live, 'guard'), \
                 mock.patch.object(runner, 'validate_build', return_value={'rom_file': rom.name}), \
                 mock.patch.object(runner, 'sc64_session') as session:
                with self.assertRaises(sc64_lock.SC64LockError):
                    runner.main()
                session.assert_not_called()
            runner = importlib.import_module('run_graphics_interleave_probe_physical_v1')
            with mock.patch.object(sys, 'argv', ['runner', '--output', str(root / 'out')]), \
                 mock.patch.dict(os.environ, {'T64_SC64_RESERVATION_NAME': 'chatgpt-232a'}), \
                 mock.patch.object(runner.live, 'guard'), mock.patch.object(runner, 'ROM', rom), \
                 mock.patch.object(runner, 'ROM_SHA', hashlib.sha256(b'unmarked').hexdigest()), \
                 mock.patch.object(runner, 'sc64_session') as session:
                with self.assertRaises(sc64_lock.SC64LockError):
                    runner.main()
                session.assert_not_called()
            source = Path(__file__).resolve().parents[1] / 'benchmarks/n64/synthetic_token_pipeline_v1/run_physical.py'
            spec = importlib.util.spec_from_file_location('synthetic_token_run_physical', source)
            runner = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(runner)
            (root / 'synthetic_token.z64').write_bytes(b'unmarked')
            park = root / 'park.z64'
            park.write_bytes(b'park')
            park.with_name('current.sha256').write_text(hashlib.sha256(b'park').hexdigest())
            with mock.patch.object(sys, 'argv', ['runner', '--build', str(root), '--output', str(root / 'out')]), \
                 mock.patch.object(runner, 'PRIVATE', root), mock.patch.object(runner, 'PARK', park), \
                 mock.patch.object(runner, 'validate_build', return_value={}), \
                 mock.patch.object(runner, '_recorded_rowpair_session') as session:
                with self.assertRaises(sc64_lock.SC64LockError):
                    runner.main()
                session.assert_not_called()

    def test_other_direct_uploads_reject_before_console_access(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, RELEASED_HOLD, clear=True):
            root = Path(d)
            bench = root / 'benchmarks/n64'
            (bench / 'build').mkdir(parents=True)
            (bench / 'engram_microbench.z64').write_bytes(b'unmarked')
            (bench / 'sd_engram_probe.z64').write_bytes(b'unmarked')
            (bench / 'build/engram_microbench.elf').write_bytes(b'elf')
            for name in ('run_engram_microbench_physical', 'run_sd_measured_physical'):
                with self.subTest(runner=name):
                    runner = importlib.import_module(name)
                    with mock.patch.object(runner, 'ROOT', root), \
                         mock.patch.object(runner, 'sc64_session') as session, \
                         mock.patch.object(sys, 'argv', [name]):
                        with self.assertRaises(sc64_lock.SC64LockError):
                            if name == 'run_sd_measured_physical':
                                runner.run_single_capture(1, root / 'captures', 1, 1)
                            else:
                                runner.main()
                        session.assert_not_called()
            runner = importlib.import_module('step0_console_sanity')
            with mock.patch.object(runner, 'KNOWN_GOOD_ROM', bench / 'sd_engram_probe.z64'), \
                 mock.patch.object(runner, 'sc64_session') as session, \
                 contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(sc64_lock.SC64LockError):
                    runner.main()
                session.assert_not_called()
            runner = importlib.import_module('sc64_physical_harness')
            with mock.patch.object(runner, 'guard'), \
                 mock.patch.object(runner, 'require_sc64_port_free') as port:
                with self.assertRaises(sc64_lock.SC64LockError):
                    runner.cmd_upload(SimpleNamespace(rom=bench / 'sd_engram_probe.z64'))
                port.assert_not_called()

    def test_probe_direct_uploads_reject_before_session(self):
        pi_runners = ('run_pi_timing_sweep_physical', 'run_pi_timing_v2_physical',
                      'run_pi_timing_v2_warm_physical', 'run_pi_timing_v2_write_physical')
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, RELEASED_HOLD, clear=True):
            rom = Path(d) / 'probe.z64'
            rom.write_bytes(b'unmarked')
            for name in pi_runners:
                with self.subTest(runner=name):
                    runner = importlib.import_module(name)
                    with mock.patch.object(sys, 'argv', [name, '--rom', str(rom)]), \
                         mock.patch.object(runner, 'sc64_session') as session:
                        with self.assertRaises(sc64_lock.SC64LockError):
                            runner.main()
                        session.assert_not_called()
            for name in ('run_sd_pi_overlap_physical', 'run_sd_tail_probe_physical'):
                with self.subTest(runner=name):
                    runner = importlib.import_module(name)
                    with mock.patch.object(runner, 'ROM', rom), \
                         mock.patch.object(runner, 'sc64_session') as session, \
                         mock.patch.object(sys, 'argv', [name]):
                        with self.assertRaises(sc64_lock.SC64LockError):
                            if name == 'run_sd_tail_probe_physical':
                                runner.run_once(1, Path(d), 1, 1)
                            else:
                                runner.main()
                        session.assert_not_called()

    def test_staged_streaming_validates_all_roms_before_session(self):
        runner = importlib.import_module('run_sd_streaming_probe_physical')
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, RELEASED_HOLD, clear=True):
            root = Path(d)
            for mode in ('pa', 'pb', 'pc'):
                (root / f'sd_streaming_probe_{mode}.z64').write_bytes(
                    b'unmarked' if mode == 'pc' else b'T64STATUS1')
            with mock.patch.object(runner, 'ROM_DIR', root), \
                 mock.patch.object(runner, 'RESULTS', root / 'results'), \
                 mock.patch.object(runner, 'sc64_session') as session, \
                 mock.patch.object(sys, 'argv', ['runner', '--staged-chain']):
                with self.assertRaises(sc64_lock.SC64LockError):
                    runner.main()
                session.assert_not_called()

    def test_heldout_direct_uploads_reject_before_session(self):
        runners = {
            'run_heldout_x5_v4_physical': 'v4.z64',
            'run_heldout_x5_v5_physical': 'v5.z64',
            'run_heldout_x5_pingpong_v1_physical': 'heldout_x5_pingpong_v1.z64',
            'run_heldout_x5_pingpong_v2_physical': 'heldout_x5_pingpong_v2.z64',
            'run_heldout_x5_pingpong_v3_physical': 'heldout_x5_pingpong_v3.z64',
            'run_heldout_c_moe_v1_physical': 'heldout_c_moe_v1.z64',
            'run_heldout_moe_v3_physical': 'heldout_moe_v3.z64',
        }
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, RELEASED_HOLD, clear=True):
            build = Path(d) / 'build'
            build.mkdir()
            out = Path(d) / 'output'
            for name, rom_name in runners.items():
                with self.subTest(runner=name):
                    runner = importlib.import_module(name)
                    (build / rom_name).write_bytes(b'unmarked')
                    argv = [name, '--build', str(build), '--output', str(out)]
                    with mock.patch.object(sys, 'argv', argv), \
                         mock.patch.object(runner.live, 'guard'), \
                         mock.patch.object(runner, 'validate_build', return_value={'rom_file': rom_name}), \
                         mock.patch.object(runner, 'sc64_session') as session:
                        with self.assertRaises(sc64_lock.SC64LockError):
                            runner.main()
                        session.assert_not_called()
                        self.assertFalse(out.exists())

    def test_marker_boundary_and_missing(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(sc64_lock, 'PARK_SHA256', Path(d) / 'absent'), mock.patch.dict(os.environ, RELEASED_HOLD, clear=True):
            rom = Path(d) / 'rom.z64'
            rom.write_bytes(b'x' * (1024 * 1024 - 4) + b'T64STATUS1')
            sc64_lock.require_rom_status(rom)
            rom.write_bytes(b'no status')
            with self.assertRaises(sc64_lock.SC64LockError):
                sc64_lock.require_rom_status(rom)

    def test_park_digest_and_logged_override(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, RELEASED_HOLD, clear=True):
            rom, pin = Path(d) / 'rom.z64', Path(d) / 'park.sha256'
            rom.write_bytes(b'park')
            pin.write_text(hashlib.sha256(b'park').hexdigest())
            with mock.patch.object(sc64_lock, 'PARK_SHA256', pin):
                with self.assertRaises(sc64_lock.SC64LockError): sc64_lock.require_rom_status(rom)
                rom.write_bytes(b'other')
                with self.assertRaises(sc64_lock.SC64LockError): sc64_lock.require_rom_status(rom)
                with mock.patch.dict(os.environ, {'T64_ALLOW_NO_STATUS': '1'}), contextlib.redirect_stderr(io.StringIO()) as log:
                    sc64_lock.require_rom_status(rom)
                self.assertIn('T64_ALLOW_NO_STATUS=1', log.getvalue())
                self.assertIn(hashlib.sha256(b'other').hexdigest(), log.getvalue())

    def test_shared_upload_guard_runs_before_deployer(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(sc64_lock, 'PARK_SHA256', Path(d) / 'missing'), mock.patch.dict(os.environ, RELEASED_HOLD, clear=True):
            rom = Path(d) / 'rom.z64'
            rom.write_bytes(b'unmarked')
            # Hold behavior is covered separately with isolated state; this
            # test targets the ROM-status guard and never invokes a deployer.
            with mock.patch.object(sc64_live.sc64_hold, 'admission', side_effect=lambda **_: contextlib.nullcontext()), \
                 mock.patch.object(sc64_live, 'repo_run') as run:
                with self.assertRaises(sc64_lock.SC64LockError):
                    sc64_live.deployer_cmd('port', ['upload', '--no-shadow', str(rom)])
                run.assert_not_called()
                rom.write_bytes(b'T64STATUS1')
                run.return_value = subprocess.CompletedProcess([], 0)
                sc64_live.deployer_cmd('port', ['upload', '--no-shadow', str(rom)])
                run.assert_called_once()


if __name__ == '__main__':
    unittest.main()
