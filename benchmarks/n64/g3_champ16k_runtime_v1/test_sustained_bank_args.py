#!/usr/bin/env python3
"""Fail-closed physical preflight for alternate bank geometry; no console access."""
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
import run_sustained_physical as runner

def digest(b):
    return hashlib.sha256(b).hexdigest()

with tempfile.TemporaryDirectory(dir=Path.cwd()) as d:
    root = Path(d)
    bank = b'x' * (512 * 3)
    (root/'bank').write_bytes(bank)
    (root/'verify').write_bytes(b'verify T64STATUS1')
    (root/'expected').write_text(''.join(f'{i} 0 0 00000000 0 0 0 0 0\n' for i in range(128)))
    (root/'rom').write_bytes(b'rom T64STATUS1')
    (root/'elf').write_bytes(b'elf')
    (root/'oracle').mkdir()
    (root/'oracle/weights_full.bin').write_bytes(b'weights')
    manifest = {'engram_layout': {'sector_extents': [[9000, 3]], 'sectors_needed': 3},
                'rom_file': 'rom', 'elf_file': 'elf',
                'rom_sha256': digest(b'rom T64STATUS1'), 'elf_sha256': digest(b'elf')}
    def invoke(extra, error=None, *, live=False):
        (root/'manifest.json').write_text(json.dumps(manifest))
        argv = ['test', '--build', str(root), '--bank', str(root/'bank'),
                '--verify-rom', str(root/'verify'), '--expected', str(root/'expected'),
                '--output', str(root/'out'), '--bank-sha256', digest(bank)] + extra
        if not live:
            argv.append('--dry-run')
        with patch.object(sys, 'argv', argv), patch.object(runner.live, 'guard') as guard, patch.object(runner, 'sc64_session') as session:
            try:
                result = runner.main()
            except (ValueError, SystemExit) as exc:
                assert error is not None and isinstance(exc, error)
                if live:
                    assert exc.code == 2
            else:
                assert error is None and result == 0
            guard.assert_not_called()
            session.assert_not_called()
        assert not (root/'out').exists()
    invoke([], SystemExit, live=True)
    invoke([])
    invoke(['--bank-sha256', '0'*64], ValueError)
    invoke(['--verify-timeout', '900'], ValueError)
    invoke(['--wait-timeout', '0'], ValueError)
    invoke(['--wait-timeout', '1800'])
    manifest['engram_layout']['sectors_needed'] = 4
    invoke([], ValueError)
    manifest['engram_layout']['sectors_needed'] = 3
    manifest['engram_layout']['sector_extents'] = [[9000, 2]]
    invoke([], ValueError)
    manifest['engram_layout']['sector_extents'] = [[9000, 3]]
    invoke(['--verify-timeout', '900', '--hold-timeout', '1800'])
print('PASS: alternate bank size/SHA/extents/timeouts fail closed; console not touched')

assert runner.parse_t75_summary('',False) is None
valid='T64BENCH,G3_T75_SUMMARY,count=128,total_ticks=256,min_ticks=1,max_ticks=3,ticks_per_sec=46875000'
assert runner.parse_t75_summary(valid,True)['total_ticks']==256
for bad in ('',valid.replace('count=128','count=127'),valid.replace('total_ticks=256','total_ticks=999999'),valid+'\n'+valid):
    try: runner.parse_t75_summary(bad,True)
    except ValueError: pass
    else: raise AssertionError('invalid T75 timing accepted')
print('PASS: T75 timing summary and rejection')
