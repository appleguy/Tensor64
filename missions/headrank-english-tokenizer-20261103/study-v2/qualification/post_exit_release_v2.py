#!/usr/bin/env python3
"""Native parent recovery only: verify dead worker and safe device before CAS."""
from __future__ import annotations
import argparse
import ctypes
from ctypes import wintypes
import datetime as dt
import importlib
import json
import os
from pathlib import Path
import sys
import lifecycle_v2 as lifecycle


def worker_has_exited(pid):
    if os.name != 'nt' or pid <= 0:
        raise RuntimeError('Native Windows process identity required')
    k = ctypes.WinDLL('kernel32', use_last_error=True)
    k.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
    k.OpenProcess.restype = wintypes.HANDLE
    k.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
    k.GetExitCodeProcess.restype = wintypes.BOOL
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    k.CloseHandle.restype = wintypes.BOOL
    h = k.OpenProcess(0x1000, False, pid)
    if not h:
        error = ctypes.get_last_error()
        if error == 87:  # ERROR_INVALID_PARAMETER: no such process
            return True
        raise OSError(error, 'Cannot establish worker exit; retain lease')
    try:
        code = wintypes.DWORD()
        if not k.GetExitCodeProcess(h, ctypes.byref(code)):
            raise ctypes.WinError(ctypes.get_last_error())
        return code.value != 259  # STILL_ACTIVE
    finally:
        k.CloseHandle(h)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run-out', type=Path, required=True)
    p.add_argument('--release', action='store_true')
    args = p.parse_args()
    if os.name != 'nt':
        raise RuntimeError('Native Windows only')
    out = args.run_out
    r = json.loads((out / 'RUN_RECEIPT.json').read_text(encoding='utf-8'))
    pins = r['source_pins']
    rel = 'missions/headrank-english-tokenizer-20261103/study-v2/qualification/'
    attested = lifecycle.attest_loaded_source(pins, {
        rel + 'post_exit_release_v2.py': __file__,
        rel + 'lifecycle_v2.py': lifecycle.__file__,
    })
    pid, gpu, holder = r['worker_pid'], r['target_gpu'], r['lease_holder']
    if gpu not in (1, 2) or holder != f'SCO-513-rankpair-gpu{gpu}-{pid}':
        raise RuntimeError('Receipt does not identify this bounded owner')
    if not worker_has_exited(pid):
        raise RuntimeError('Worker is still alive or PID has been reused; retain lease')
    source = out / 'source'
    lab_rel = 'experiments/teacher_transfer_v1/tokenizer_lab_v1/'
    lifecycle.attest_loaded_source(pins, {
        lab_rel + name: source / lab_rel / name
        for name in ('gpu_projection.py', 'gpu2_mellum_ce_canary.py')})
    sys.path.insert(0, str(source / lab_rel))
    admission = importlib.import_module('gpu_projection')
    ce = importlib.import_module('gpu2_mellum_ce_canary')
    admission.GPU_INDEX = gpu
    admission.GPU_UUID = admission.GPU_UUIDS[gpu]
    if admission.GPU_UUID != r['target_uuid']:
        raise RuntimeError('Pinned device identity drift')
    rows = [s.split('\t') for s in admission.LEASE.read_text(encoding='utf-8-sig').splitlines()]
    current = [s for s in rows if len(s) == 5 and s[0] == str(gpu)]
    if len(current) != 1 or current[0][1] not in (holder, 'free'):
        raise RuntimeError('Lease changed owner; do not clear another holder')
    audit = {'schema': 'sco513-post-exit-release-v2', 'evidence': 'HOST',
             'worker_pid': pid, 'worker_exit_verified': True, 'expected_holder': holder,
             'executed_source_attestation': attested, 'requested_release': args.release,
             'utc': dt.datetime.now(dt.timezone.utc).isoformat()}
    if current[0][1] == 'free':
        audit['action'] = 'already_free_no_mutation'
    else:
        audit['idle_ollama'] = ce.verify_idle_ollama()
        audit['fresh_preflight'] = admission.gpu_preflight()
        if args.release:
            admission.atomic_lease(holder, 'free',
                'SCO-513 parent verified terminated worker and fresh GPU admission', '')
            audit['action'] = 'expected_holder_cas_released'
        else:
            audit['action'] = 'eligible_release_preview_only'
    audit['canonical_lease_free'] = any(s.startswith(str(gpu) + '\tfree\t')
        for s in admission.LEASE.read_text(encoding='utf-8-sig').splitlines())
    with (out / 'POST_EXIT_RELEASE.json').open('x', encoding='utf-8') as f:
        json.dump(audit, f, indent=2, sort_keys=True)
        f.write('\n')
    print(json.dumps(audit, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
