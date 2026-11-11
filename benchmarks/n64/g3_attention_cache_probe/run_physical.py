#!/usr/bin/env python3
"""Run the cache wrapper probe twice under the shared SC64 session; preserve raw logs."""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import select
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts'))
import sc64_live as live
from sc64_lock import sc64_session


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rom', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--port')
    args = p.parse_args()
    rom = args.rom.resolve()
    out = args.output.resolve()
    if out.exists():
        raise SystemExit('output already exists')
    live.guard()
    digest = hashlib.sha256(rom.read_bytes()).hexdigest()
    with sc64_session('G3 attention cache probe', wait_timeout=3600, hold_timeout=1200,
                      preflight_ping=True, teardown_reboot=True):
        out.mkdir(parents=True, exist_ok=False)
        shutil.copyfile(rom, out / rom.name)
        (out / 'rom_sha256.txt').write_text(digest + '\n')
        port = live.choose_port(args.port)
        for repeat in range(2):
            cp = live.deployer_cmd(port, ['upload', '--reboot', '--save-type', 'sram', '--no-shadow', str(rom)], timeout=180)
            (out / f'upload-{repeat}.log').write_text(cp.stdout + cp.stderr)
            if cp.returncode:
                raise RuntimeError('upload failed')
            proc = live.debug_process(port)
            done = False
            pending = ''
            try:
                with (out / f'guest-{repeat}.log').open('w') as log:
                    deadline = time.monotonic() + 180
                    while time.monotonic() < deadline and not done:
                        ready, _, _ = select.select([proc.stdout.fileno()], [], [], 0.25)
                        if not ready:
                            if proc.poll() is not None:
                                break
                            continue
                        chunk = os.read(proc.stdout.fileno(), 65536)
                        if not chunk:
                            break
                        text = chunk.decode('utf-8', errors='replace')
                        log.write(text); log.flush()
                        pending += text
                        while '\n' in pending:
                            line, pending = pending.split('\n', 1)
                            if 'T64BENCH,G3_ATTNCACHE_FAIL,' in line or 'T64BENCH,CRASH,' in line:
                                raise RuntimeError(line)
                            if 'T64BENCH,G3_ATTNCACHE_DONE,1' in line:
                                done = True
            finally:
                live.terminate_child(proc)
            if not done:
                raise RuntimeError('missing successful completion')
            lines = (out / f'guest-{repeat}.log').read_text().splitlines()
            samples = [s for s in lines if 'T64BENCH,G3_ATTNCACHE,block=' in s]
            expected_sizes = (512, 1024, 2048, 4096, 4096, 2048, 1024, 512)
            pattern = re.compile(r'block=(\d+),n=(\d+),pattern=(\d+),mode=(\d+),rep=(\d+),ticks=(\d+)')
            seen = set()
            for line in samples:
                match = pattern.search(line)
                if not match:
                    raise RuntimeError('malformed sample')
                block, n, variant, mode, rep, ticks = map(int, match.groups())
                key = (block, variant, mode, rep)
                if (block >= len(expected_sizes) or n != expected_sizes[block] or
                        variant not in range(2) or mode not in range(2) or rep not in range(9) or ticks <= 0 or
                        key in seen):
                    raise RuntimeError(f'invalid sample: {line}')
                seen.add(key)
            if len(seen) != 288:
                raise RuntimeError(f'incomplete sample set: {len(seen)}')
        (out / 'receipt.json').write_text(json.dumps({'rom_sha256': digest, 'port': port, 'repeats': 2, 'samples_per_repeat': 288}, indent=2) + '\n')

if __name__ == '__main__':
    main()
