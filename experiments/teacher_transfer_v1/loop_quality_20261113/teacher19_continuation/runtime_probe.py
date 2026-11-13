#!/usr/bin/env python3
"""CPU-only WSL runtime identity check; not GPU admission, fit or equivalence."""
import hashlib
import importlib.metadata as metadata
import json
import os
import sys
import sysconfig

# Probe hides CUDA before importing torch; importing this module is side-effect free.

BASELINE = {'torch': '2.14.1+cu126', 'triton': '3.8.0', 'numpy': '1.26.4', 'tokenizers': '0.20.3'}
ABI = 'cpython-312-x86_64-linux-gnu'


def mismatches(versions, abi, cuda):
    issues = [name for name, required in BASELINE.items() if versions.get(name) != required]
    if abi != ABI:
        issues.append('SOABI')
    if cuda != '12.6':
        issues.append('torch_cuda_build')
    return issues


def digest_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def probe():
    if 'torch' in sys.modules:
        raise RuntimeError('torch already imported; CUDA hiding is not assured')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    sys.dont_write_bytecode = True
    versions, metadata_hashes = {}, {}
    for name in BASELINE:
        try:
            dist = metadata.distribution(name)
            versions[name] = dist.version
            text = dist.read_text('METADATA')
            metadata_hashes[name] = hashlib.sha256(text.encode()).hexdigest() if text is not None else None
        except metadata.PackageNotFoundError:
            versions[name] = None
            metadata_hashes[name] = None
    cuda = None
    extension = None
    if versions['torch'] is not None:
        import torch
        cuda = torch.version.cuda
        extension = {'path': torch._C.__file__, 'sha256': digest_file(torch._C.__file__)}
    abi = sysconfig.get_config_var('SOABI')
    return {'baseline_mismatches': mismatches(versions, abi, cuda), 'versions': versions,
            'soabi': abi, 'torch_cuda_build': cuda, 'metadata_sha256': metadata_hashes,
            'python_executable': sys.executable, 'python_executable_sha256': digest_file(sys.executable),
            'torch_core_extension': extension, 'cuda_visible_devices': os.environ['CUDA_VISIBLE_DEVICES'],
            'package_bytes_fully_pinned': False, 'gpu_fit_tested': False, 'admitted': False}


if __name__ == '__main__':
    report = probe()
    print(json.dumps(report, sort_keys=True))
    sys.exit(1 if report['baseline_mismatches'] else 0)
