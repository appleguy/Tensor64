#!/usr/bin/env python3
"""CPU-only reproduction of full Engram rows and their packed bank in a new directory."""
import argparse
import filecmp
import hashlib
import json
import platform
import sys
import time
import types
from pathlib import Path

repo = Path(__file__).resolve().parents[3]
scripts = types.ModuleType("scripts")
scripts.__path__ = [str(repo / "scripts")]
sys.modules["scripts"] = scripts

import numpy as np
import torch
from codesign.tools.sol11_sd_bank import architecture_geometry, build
from experiments.g2b_sft_design import export_checkpoint_intermediate as source

EXPECTED = '8f5d318a8d4f15c988b92ba89d4fc67ed5a8cf1da8575f0f2179b80db4217408'
ARCH = source.ARCH_SHA


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ('checkpoint', 'architecture', 'retained', 'out'):
        p.add_argument('--' + arg, type=Path, required=True)
    a = p.parse_args()
    a.out.mkdir(mode=0o700, parents=False, exist_ok=False)
    report = {'schema': 'engram-row-reproduction-v1', 'status': 'in_progress',
              'checkpoint': str(a.checkpoint), 'architecture': str(a.architecture),
              'retained': str(a.retained), 'output': str(a.out), 'rows': [],
              'python': sys.version, 'torch': torch.__version__, 'numpy': np.__version__,
              'platform': platform.platform(), 'started_unix': time.time()}
    def save():
        (a.out / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    save()
    try:
        torch.set_num_threads(4)
        if source.sha(a.architecture) != ARCH: raise ValueError('architecture hash mismatch')
        meta = json.loads((a.retained / 'sol11_bank.bin.json').read_text())
        manifest = json.loads((a.retained / 'manifest.json').read_text())
        geometry = architecture_geometry(a.architecture)
        model = source.read_checkpoint(a.checkpoint, EXPECTED, json.loads(a.architecture.read_text()))
        if [t.shape[0] for t in model.engram.tables] != geometry['rows']:
            raise ValueError('table geometry mismatch')
        paths = []
        for i, table in enumerate(model.engram.tables):
            dest = a.out / f'table{i}.rows34'
            source._raw_rows(table, dest)
            retained = a.retained / 'trained_rows' / dest.name
            item = {'table': i, 'shape': list(table.shape), 'bytes': dest.stat().st_size,
                    'regenerated_sha256': source.sha(dest), 'retained_sha256': source.sha(retained),
                    'pinned_sha256': meta['tables'][i]['source_sha256'],
                    'byte_equal': filecmp.cmp(dest, retained, shallow=False)}
            item['hashes_match'] = item['regenerated_sha256'] == item['retained_sha256'] == item['pinned_sha256']
            report['rows'].append(item); save()
            print(json.dumps(item), flush=True)
            if not item['byte_equal'] or not item['hashes_match']: raise ValueError(f'table {i} differs')
            paths.append(dest)
        del model
        bank = a.out / 'sol11_bank.bin'
        packed = build(a.checkpoint, paths, bank, synthetic=False, geometry=geometry)
        original = a.retained / 'sol11_bank.bin'
        report['bank'] = {'bytes': bank.stat().st_size, 'regenerated_sha256': source.sha(bank),
                          'retained_sha256': source.sha(original), 'pinned_sha256': meta['sha256'],
                          'export_manifest_sha256': manifest['files']['sol11_bank.bin']['sha256'],
                          'byte_equal': filecmp.cmp(bank, original, shallow=False),
                          'packer_sha256': packed['sha256']}
        b = report['bank']
        if not b['byte_equal'] or len({b[k] for k in ('regenerated_sha256', 'retained_sha256', 'pinned_sha256', 'export_manifest_sha256', 'packer_sha256')}) != 1:
            raise ValueError('bank differs')
        if source.sha(a.checkpoint) != EXPECTED or source.sha(a.architecture) != ARCH:
            raise ValueError('input changed during run')
        report['status'] = 'pass'
    except BaseException as e:
        report['status'] = 'failed'; report['error'] = repr(e)
        raise
    finally:
        report['finished_unix'] = time.time(); save()
    print(json.dumps(report['bank']), flush=True)

if __name__ == '__main__': main()
