import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock
from codesign.binding_chain_750.lever10 import build_optin

class WrapperTest(unittest.TestCase):
    def test_off_delegates_and_on_stages_before_make(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled), tempfile.TemporaryDirectory(dir=build_optin.HERE) as temp:
                out = Path(temp)
                cdir = out / 'g5l2/source/benchmarks/n64/e2e_decoder_v1'
                cdir.mkdir(parents=True)
                seen = []
                def fake_stage(path):
                    seen.append(('stage', path))
                    for name in ('main.c','e2e_core.c','Makefile','rsp_l10_guest.S','guest_probe.c','guest_probe.h'):
                        (path / name).write_text(name)
                def fake_run(argv, *args, **kwargs):
                    seen.append(('make', argv))
                def fake_builder(*args, **kwargs):
                    import subprocess
                    subprocess.run(['make', f'PROJECT_ROOT={out / "g5l2/source"}', 'ROM_BUILD_ID=base'])
                    (out / 'g5l2/x5v6_g5l2.z64').write_bytes(b'rom')
                    (out / 'g5l2/x5v6_g5l2.elf').write_bytes(b'elf')
                args = ['build_optin.py', '--output-root', str(out)]
                if enabled:
                    args += [build_optin.FLAG, '--g3-sustained', '--g3-physical', '--g3-t75']
                with mock.patch.object(sys, 'argv', args), mock.patch.object(build_optin.runpy, 'run_path', fake_builder), mock.patch.object(build_optin.subprocess, 'run', fake_run), mock.patch('codesign.binding_chain_750.lever10.stage_guest.stage', fake_stage):
                    build_optin.main()
                self.assertEqual([x[0] for x in seen], ['stage', 'make'] if enabled else ['make'])
                make_args = seen[-1][1]
                self.assertTrue(any(str(a).startswith('ROM_BUILD_ID=base:l10-') for a in make_args) if enabled else 'ROM_BUILD_ID=base' in make_args)

    def test_rejects_outside_root_and_missing_guard(self):
        for args in (['--output-root', '/tmp/l10'], ['--output-root', str(build_optin.HERE / 'x'), build_optin.FLAG]):
            with mock.patch.object(sys, 'argv', ['build_optin.py', *args]), self.assertRaises(SystemExit):
                build_optin.main()

if __name__ == '__main__': unittest.main()
