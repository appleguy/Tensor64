#!/usr/bin/env python3
"""Fail-closed physical preflight for alternate bank geometry; no console access."""
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch
import run_sustained_physical as runner

class ReachedSession(Exception):
    pass

def digest(b):
    return hashlib.sha256(b).hexdigest()

with tempfile.TemporaryDirectory() as d:
    root = Path(d)
    bank = b'x' * (512 * 3)
    (root/'bank').write_bytes(bank)
    (root/'verify').write_bytes(b'verify')
    (root/'expected').write_text(''.join(f'{i} 0 0 00000000 0 0 0 0 0\n' for i in range(128)))
    (root/'rom').write_bytes(b'rom')
    (root/'elf').write_bytes(b'elf')
    (root/'oracle').mkdir()
    (root/'oracle/weights_full.bin').write_bytes(b'weights')
    manifest = {'engram_layout': {'sector_extents': [[9000, 3]], 'sectors_needed': 3},
                'rom_file': 'rom', 'elf_file': 'elf',
                'rom_sha256': digest(b'rom'), 'elf_sha256': digest(b'elf')}
    def invoke(extra, error):
        (root/'manifest.json').write_text(json.dumps(manifest))
        argv = ['test', '--build', str(root), '--bank', str(root/'bank'),
                '--verify-rom', str(root/'verify'), '--expected', str(root/'expected'),
                '--output', str(root/'out'), '--bank-sha256', digest(bank)] + extra
        def stop(*args, **kwargs):
            raise ReachedSession()
        with patch.object(sys, 'argv', argv), patch.object(runner.live, 'guard'), patch.object(runner, 'sc64_session', stop):
            try:
                runner.main()
            except error:
                pass
            else:
                raise AssertionError(f'expected {error.__name__}')
        if (root/'out').exists():
            import shutil
            shutil.rmtree(root/'out')
    invoke([], ReachedSession)
    invoke(['--bank-sha256', '0'*64], ValueError)
    invoke(['--verify-timeout', '900'], ValueError)
    manifest['engram_layout']['sectors_needed'] = 4
    invoke([], ValueError)
    manifest['engram_layout']['sectors_needed'] = 3
    manifest['engram_layout']['sector_extents'] = [[9000, 2]]
    invoke([], ValueError)
    manifest['engram_layout']['sector_extents'] = [[9000, 3]]
    invoke(['--verify-timeout', '900', '--hold-timeout', '1500'], ReachedSession)
print('PASS: alternate bank size/SHA/extents/timeouts fail closed; console not touched')
