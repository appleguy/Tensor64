#!/usr/bin/env python3
"""Console operator: upload one parameterized ROM and save its USB log."""
import argparse
import hashlib
import os
from pathlib import Path
import select
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / 'scripts'))
from sc64_lock import sc64_session
from t64_screens import collect_screens, write_screens
import sc64_live as live
from decode import decode


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--mode', choices=('4k', '64k', 'small', 'token', 'token-noprof', 'armload', 'clockbridge', 'armsettle'), default='4k')
    p.add_argument('--out', type=Path, required=True, help='new output directory')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    rom = args.out / 'profiler.z64'
    subprocess.run([sys.executable, str(HERE / 'configure.py'), str(HERE / 'profiler.z64'), str(rom), args.mode], check=True)
    (args.out / 'sha256.txt').write_text(hashlib.sha256(rom.read_bytes()).hexdigest() + '\n')
    with sc64_session('SC64 profiler probe', wait_timeout=300, hold_timeout=180, preflight_ping=True, teardown_reboot=True) as session:
        session.identify()
        port = live.choose_port()
        cp = live.deployer_cmd(port, ['upload', '--reboot', '--no-shadow', str(rom.resolve())], timeout=120)
        (args.out / 'upload.log').write_text(cp.stdout + cp.stderr)
        cp.check_returncode()
        proc = live.debug_process_bytes(port, cwd=args.out.resolve())
        data = bytearray()
        try:
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline:
                ready, _, _ = select.select([proc.stdout], [], [], min(1, max(0, deadline-time.monotonic())))
                if ready:
                    chunk = os.read(proc.stdout.fileno(), 65536)
                    if not chunk: break
                    data.extend(chunk)
                    if b'T64PROF,DONE' in data or b'T64PROF,ERROR' in data: break
                elif proc.poll() is not None: break
        finally:
            live.terminate_child(proc)
            (args.out / 'guest_usb.log').write_bytes(data)
            write_screens(args.out, collect_screens(args.out, data.decode(errors='replace')))
    if args.mode == 'armsettle':
        print('\n'.join(l for l in data.decode(errors='replace').splitlines() if 'ARMSETTLE' in l))
        return
    if args.mode == 'clockbridge':
        print([l for l in data.decode(errors='replace').splitlines() if 'T64CLK' in l])
        return
    if args.mode == 'armload':
        print([l for l in data.decode(errors='replace').splitlines() if 'ARMLOAD' in l])
        return
    import json
    rows = decode(data.decode(errors='replace'))
    (args.out / 'records.jsonl').write_text(''.join(json.dumps(row, sort_keys=True) + '\n' for row in rows))
    print(f'{len(rows)} records: {args.out / "records.jsonl"}')

if __name__ == '__main__':
    main()
