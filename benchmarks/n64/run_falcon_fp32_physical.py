#!/usr/bin/env python3
"""Run the Falcon FP32 ROM on the console; compare token ids + hidden CRCs to the host FP32 reference."""
import argparse
import json
import os
import re
import select
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
from sc64_lock import sc64_session, require_rom_status
import sc64_live as live

TOKEN = re.compile(r'T64BENCH,FALCON_TOKEN,n=(\d+),id=(\d+),hidden_crc=([0-9a-fA-F]{8})')
DONE = b'T64BENCH,FALCON_EXIT,'


def capture(proc, timeout, marker):
    data = bytearray()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline and marker not in data:
        ready, _, _ = select.select([proc.stdout.fileno()], [], [], 0.25)
        if not ready:
            if proc.poll() is not None:
                break
            continue
        chunk = os.read(proc.stdout.fileno(), 65536)
        if not chunk:
            break
        data.extend(chunk)
        sys.stdout.write(chunk.decode('utf-8', errors='replace'))
        sys.stdout.flush()
    return bytes(data)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rom', type=Path, required=True)
    ap.add_argument('--expected', type=Path, required=True, help='host rows: n id hidden_crc')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--timeout', type=int, default=2900)
    ap.add_argument('--prior-log', type=Path, action='append', default=[], help='earlier guest log(s) whose tokens seed the merge when resuming')
    ap.add_argument('--max-sessions', type=int, default=6)
    args = ap.parse_args()
    rom = args.rom.resolve()
    rows = [(int(a), int(b), c.lower()) for a, b, c in
            (l.split() for l in args.expected.read_text().splitlines() if l.strip())]
    if args.output.exists():
        raise ValueError('output must not already exist')
    require_rom_status(rom)
    args.output.mkdir(parents=True)
    result = {'passed': False, 'tokens_expected': len(rows), 'sessions': []}
    merged = {}
    for pl in args.prior_log:
        for n, i, c in TOKEN.findall(pl.read_text(errors='replace')):
            merged[int(n)] = (int(n), int(i), c.lower())
    EXIT = re.compile(r'T64BENCH,FALCON_EXIT,(\d+)')
    for sess_no in range(1, args.max_sessions + 1):
        with sc64_session(f'Falcon FP32 SD-streamed decode session {sess_no}', wait_timeout=3600,
                          hold_timeout=min(args.timeout + 600, 3300), preflight_ping=True,
                          teardown_reboot=True) as session:
            ftdi, serial = live.discover_ports()
            if len(ftdi) != 1 or not serial:
                raise RuntimeError(f'expected one FTDI and serial port; got {ftdi}/{serial}')
            port = ftdi[0]
            cp = live.deployer_cmd(port, ['upload', '--reboot', '--save-type', 'sram',
                                          '--no-shadow', str(rom)], timeout=120)
            (args.output / f'upload{sess_no}.log').write_text(cp.stdout + cp.stderr, encoding='utf-8')
            if cp.returncode:
                raise RuntimeError('ROM upload failed')
            session.record_rom(rom)
            proc = live.debug_process_bytes(port, cwd=args.output)
            try:
                payload = capture(proc, args.timeout, DONE)
            finally:
                live.terminate_child(proc)
            (args.output / f'guest{sess_no}.log').write_bytes(payload)
            text = payload.decode('utf-8', errors='replace')
            for n, i, c in TOKEN.findall(text):
                merged[int(n)] = (int(n), int(i), c.lower())
            m = EXIT.search(text)
            code = int(m.group(1)) if m else -1
            result['sessions'].append({'n': sess_no, 'exit': code, 'tokens_total': len(merged)})
            (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
            if code == 1:
                break
            if code != 2 and not (code == -1 and "FALCON_CHECKPOINT" in text):
                break
    got = [merged[k] for k in sorted(merged)]
    result['tokens'] = got
    result['ids_match'] = [g[:2] for g in got] == [r[:2] for r in rows[:len(got)]]
    result['crc_match'] = got == rows[:len(got)]
    result['passed'] = got == rows and bool(result['sessions']) and result['sessions'][-1]['exit'] == 1
    (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(('PASS' if result['passed'] else 'FAIL'), f'{len(got)}/{len(rows)} tokens; ids_match={result["ids_match"]} crc_match={result["crc_match"]}')
    return 0 if result['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
