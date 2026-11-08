#!/usr/bin/env python3
"""Run positive and negative export checks on an existing synthetic export."""
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from validate_export import validate, sha

source, checkpoint, architecture = map(Path, sys.argv[1:4])
with tempfile.TemporaryDirectory(dir=source.parent) as tmp:
    d = Path(tmp)
    for path in source.iterdir():
        if path.name in ('manifest.json', 'sol11_bank.bin.json'):
            shutil.copyfile(path, d / path.name)
        elif path.is_file():
            os.link(path, d / path.name)
    original = json.loads((d / 'manifest.json').read_text())
    validate(d, checkpoint, architecture)
    def rejected(label):
        try:
            validate(d, checkpoint, architecture)
        except ValueError:
            return
        raise AssertionError(f'{label} accepted')
    bad = dict(original, context=512)
    (d / 'manifest.json').write_text(json.dumps(bad))
    rejected('unsupported context')
    bad = json.loads(json.dumps(original))
    del bad['files']['g3_router.bin']
    (d / 'manifest.json').write_text(json.dumps(bad))
    rejected('missing manifest asset')
    bad = json.loads(json.dumps(original))
    bad['files']['g3_rows.bin']['sha256'] = '0' * 64
    (d / 'manifest.json').write_text(json.dumps(bad))
    rejected('wrong asset hash')
    bank = json.loads((d / 'sol11_bank.bin.json').read_text())
    bank['tables'][4]['head'] = 3
    (d / 'sol11_bank.bin.json').write_text(json.dumps(bank))
    bad = json.loads(json.dumps(original))
    side = d / 'sol11_bank.bin.json'
    bad['files'][side.name] = {'bytes': side.stat().st_size, 'sha256': sha(side)}
    (d / 'manifest.json').write_text(json.dumps(bad))
    rejected('wrong table order despite matching sidecar hash')
print('PASS: valid synthetic export, context, file set, digest and bank table order')
