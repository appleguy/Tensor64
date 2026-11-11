#!/usr/bin/env python3
"""Bounded SC64 run of a pinned numerics ROM. Raw transcript is never overwritten."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(ROOT / 'scripts'))
import sc64_live
from sc64_lock import sc64_session, reserve_console, release_reservation, live_reservations
from verify import verify


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def capture(child, output, seconds):
    deadline = time.monotonic() + seconds
    pending = b''
    while time.monotonic() < deadline:
        ready, _, _ = select.select([child.stdout], [], [], min(.5, max(0, deadline-time.monotonic())))
        if ready:
            chunk = os.read(child.stdout.fileno(), 65536)
            if not chunk:
                break
            output.write(chunk)
            output.flush()
            pending += chunk
            if b'T64CPU,DONE,' in pending and b'\n' in pending.split(b'T64CPU,DONE,', 1)[1]:
                return
            if len(pending) > 1024 * 1024:
                raise RuntimeError('capture exceeds limit')
        elif child.poll() is not None:
            break
    raise RuntimeError('capture ended without complete DONE record')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rom', type=Path, required=True)
    parser.add_argument('--rom-sha256', required=True)
    parser.add_argument('--case-list', type=Path, required=True)
    parser.add_argument('--build-id', required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    parser.add_argument('--wait-lock', type=float, default=1800)
    args = parser.parse_args()
    if args.out_dir.resolve().is_relative_to(ROOT):
        parser.error('capture directory must be outside checkout')
    if sha(args.rom) != args.rom_sha256:
        parser.error('ROM digest mismatch')
    if not 0 < args.wait_lock <= 1800:
        parser.error('lock wait must be in (0,1800]')
    args.out_dir.mkdir(parents=True, exist_ok=False)
    manifest = {'rom_sha256': args.rom_sha256, 'case_list_sha256': sha(args.case_list),
                'build_id': args.build_id, 'evidence': 'physical diagnostic; no ROM readback',
                'status': 'started', 'hardware_identity': 'not independently recorded',
                'count_clock_calibration': 'not measured'}
    reserved = False
    old_name = os.environ.get('T64_SC64_RESERVATION_NAME')
    try:
        sc64_live.guard()
        if any(r.get('who') == 't-numerics-bench' for r in live_reservations()):
            raise RuntimeError('reservation name already in use')
        reserve_console('t-numerics-bench', 31)
        reserved = True
        os.environ['T64_SC64_RESERVATION_NAME'] = 't-numerics-bench'
        manifest['pin'] = sc64_live.pin_record()
        with (args.out_dir / 'raw.log').open('xb') as raw:
            with sc64_session('numerics-store-sync', wait_timeout=args.wait_lock,
                              hold_timeout=120, preflight_ping=True, teardown_reboot=True):
                port = sc64_live.choose_port()
                manifest['port'] = port
                cp = sc64_live.deployer_cmd(port, ['upload', '--reboot', '--save-type', 'sram',
                                                    '--no-shadow', str(args.rom)], timeout=30)
                (args.out_dir / 'upload.log').write_text(cp.stdout + cp.stderr)
                if cp.returncode:
                    raise RuntimeError(f'upload failed rc={cp.returncode}')
                child = sc64_live.debug_process_bytes(port)
                try:
                    capture(child, raw, 70)
                finally:
                    sc64_live.terminate_child(child)
        if sha(args.rom) != args.rom_sha256:
            raise RuntimeError('ROM changed during session')
        result = verify((args.out_dir / 'raw.log').read_bytes(),
                        json.loads(args.case_list.read_bytes()), args.build_id)
        (args.out_dir / 'verified.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
        manifest['status'] = 'transcript_verified'
    except Exception as exc:
        manifest['status'] = 'failed'
        manifest['error'] = repr(exc)
        raise
    finally:
        if reserved: release_reservation('t-numerics-bench')
        if old_name is None: os.environ.pop('T64_SC64_RESERVATION_NAME', None)
        else: os.environ['T64_SC64_RESERVATION_NAME'] = old_name
        (args.out_dir / 'manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
    print('physical diagnostic transcript verified; ROM readback and clock calibration not established')


if __name__ == '__main__':
    main()
