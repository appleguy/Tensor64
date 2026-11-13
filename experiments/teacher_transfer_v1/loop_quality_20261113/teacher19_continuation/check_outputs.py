#!/usr/bin/env python3
"""Check and hash produced panel/export files; not admission or quality evidence."""
import hashlib
import json
from pathlib import Path
import stat

from destination_commands import TOKENIZER_SHA
from transfer_plan import FINALS

ARCH_SHA = 'e86cfa9358593cb396837787cc88db2fc4add7fef69b553c808e1efa7c953e92'
EXPORT_FILES = {'g3_rows.bin', 'z3_head.bin', 'engram_kv_fused.bin', 'engram_norms.bin',
                'g3_router.bin', 'x5_resident.bin', 'sol11_bank.bin', 'sol11_bank.bin.json'} | {
                    f'x5v6_core_{i}.bin' for i in range(5)}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def check(root, arm):
    root = Path(root)
    if arm not in FINALS or not root.is_absolute() or root.resolve(strict=True) != root:
        raise ValueError('invalid arm or root')
    # Refuse links and non-regular files anywhere in this attempt. Paths and
    # hashes only are returned; generated prompts and answers are never emitted.
    files = []
    for p in root.rglob('*'):
        mode = p.lstat().st_mode
        if stat.S_ISLNK(mode) or not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)):
            raise ValueError('unsafe output entry')
        if stat.S_ISREG(mode):
            files.append(p)
    manifest = json.loads((root / 'export/manifest.json').read_text())
    if (manifest.get('schema') != 't64-g3-export-v1' or manifest.get('checkpoint_sha256') != FINALS[arm]
            or manifest.get('architecture_sha256') != ARCH_SHA or manifest.get('tokenizer_sha256') != TOKENIZER_SHA
            or manifest.get('context') != 256 or set(manifest.get('files', {})) != EXPORT_FILES):
        raise ValueError('export identity mismatch')
    for name, info in manifest['files'].items():
        path = root / 'export' / name
        if not path.is_file() or path.stat().st_size != info.get('bytes') or sha(path) != info.get('sha256'):
            raise ValueError('export file mismatch: ' + name)
    for directory, sampler in (('panel-t75', 't75'), ('panel-greedy', 'greedy'), ('loop400', 'greedy')):
        summary = json.loads((root / directory / 'summary.json').read_text())
        if summary.get('sampler') != sampler:
            raise ValueError('panel sampler mismatch')
        count = 0
        with (root / directory / 'generations.jsonl').open(encoding='utf-8') as f:
            for line in f:
                if not line.strip():
                    raise ValueError('blank generation')
                json.loads(line)
                count += 1
        if not count or (directory == 'loop400' and count != 400):
            raise ValueError('incomplete generations')
    return {'arm': arm, 'checkpoint_sha256': FINALS[arm], 'authorization': False,
            'quality_equivalence': False,
            'files': [{'path': str(p.relative_to(root)), 'bytes': p.stat().st_size, 'sha256': sha(p)}
                      for p in sorted(files)]}
