import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from scripts import run_heldout_x5_v6_physical as runner


class BracketTest(unittest.TestCase):
    def test_artifact_is_unqualified_and_exposes_changed_inputs(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            (out / 'guest_usb.log').write_text('terminal\n')
            runner.save_host_bracket(out, {'rom': 'before'}, {'rom': 'after'}, 10, 40,
                                     'T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=1', 'fake')
            result = json.loads((out / 'host_bracket_observation.json').read_text())
            self.assertEqual(result['duration_ns'], 30)
            self.assertFalse(result['input_snapshots_match'])
            self.assertNotIn('inputs_unchanged', result)
            self.assertFalse(result['qualified_bound'])
            self.assertFalse(result['chronology_verified'])
            self.assertIn('capture binding', ' '.join(result['limitations']))

    def run_fake_capture(self, completed):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            build, out = root / 'build', root / 'out'
            build.mkdir()
            for name in ('manifest.json', 'rom', 'elf'):
                (build / name).write_text(name)
            meta = {'rom_file': 'rom', 'elf_file': 'elf', 'rom_sha256': 'test',
                    'ffn': 1, 'build': 'g5l2', 'groups': 1, 'loops_per_group': 1,
                    'rom_build_id': 'test'}
            events = []
            class Session:
                def __enter__(self): return self
                def __exit__(self, *args): pass
                def record_rom(self, *args): pass
                def record_result(self, *args): pass
            def tick():
                events.append('clock')
                return 100 if events.count('clock') == 1 else 200
            def upload(*args, **kwargs):
                events.append('upload')
                return SimpleNamespace(stdout='', stderr='', returncode=0)
            def terminal(proc, budget, cancel, log, emit):
                events.append('terminal')
                if completed:
                    log.write('T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=1\n')
                    return 'T64BENCH,SAVE_DMA_COMPLETE,DONE,seq=1', False
                log.write('partial guest output\n')
                return None, False
            argv = ['runner', '--build', str(build), '--output', str(out), '--record-host-bracket']
            with patch.object(runner.sys, 'argv', argv), patch.object(runner.live, 'guard'), \
                 patch.object(runner, 'validate_build', return_value=meta), \
                 patch.object(runner, 'require_rom_status'), patch.object(runner, 'sc64_session', return_value=Session()), \
                 patch.object(runner.live, 'choose_port', return_value='fake'), \
                 patch.object(runner, 'host_bracket_inputs', return_value={'stable': True}), \
                 patch.object(runner.time, 'monotonic_ns', side_effect=tick), \
                 patch.object(runner.subprocess, 'run', side_effect=upload), \
                 patch.object(runner.live, 'print_cp'), patch.object(runner.live, 'debug_process', return_value=object()), \
                 patch.object(runner, 'wait_for_guest_save', side_effect=terminal), \
                 patch.object(runner.live, 'terminate_child'), patch.object(runner.live, 'capture', return_value=1), \
                 patch.object(runner, 'collect_screens', return_value=[]), patch.object(runner, 'write_screens'):
                with self.assertRaisesRegex(RuntimeError if completed else TimeoutError,
                                            'SRAM capture failed' if completed else 'complete telemetry save'):
                    runner.main()
            self.assertEqual(events, ['clock', 'upload', 'terminal', 'clock'])
            if not completed:
                self.assertFalse((out / 'host_bracket_observation.json').exists())
                return
            result = json.loads((out / 'host_bracket_observation.json').read_text())
            self.assertEqual(result['duration_ns'], 100)
            self.assertTrue(result['input_snapshots_match'])
            self.assertIn('matching snapshots do not prove input stability during the interval', result['limitations'])
            self.assertFalse(result['qualified_bound'])

    def test_runner_brackets_upload_and_retains_observation_on_capture_failure(self):
        self.run_fake_capture(True)

    def test_missing_terminal_does_not_create_a_bracket(self):
        self.run_fake_capture(False)


if __name__ == '__main__':
    unittest.main()
