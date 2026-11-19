#!/usr/bin/env python3
"""Physical Falcon W8 raw-SD run: bank verifier, then full-prompt decoder with SRAM tape download.

One new output directory per run. The decode stage only runs after the bank verifier
transcript passes verify_bank_capture for the manifest extent / 201,848 sectors.
"""
import argparse
import hashlib
import json
import os
import re
import select
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'benchmarks/n64')]
from falcon_sd_bank_capture import verify_bank_capture
from sc64_lock import sc64_session, require_rom_status
import sc64_live as live
from run_falcon_sd_physical import capture

EXTENTS = Path('/Volumes/NVM/Tensor64-Private/results/falcon-w8/bank/extents.json')
SECTORS = 201848


def load_extent(path: Path = EXTENTS) -> int:
    """First LBA of the bank from the FAT extent manifest (guest-measured by run_falcon_w8_extents_physical.py)."""
    ex = json.loads(path.read_text())['extents']
    if len(ex) != 1 or ex[0]['sectors'] != SECTORS:
        raise RuntimeError(f'fragmented bank ({len(ex)} extents): the raw reader supports one extent only')
    return ex[0]['lba']


LBA = load_extent()
BANK_SHA = 'ecfc7e7a194890e285d998e91f613cf255030f928fbdf213db115cba9c8cb0a1'


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


TICKS_PER_SECOND = 46875000
TOK_RE = re.compile(r'T64BENCH,TOK,i=(\d+),id=(\d+),crc=([0-9a-f]+),ticks=(\d+),dt=(\d+)')
PIECE_RE = re.compile(r'T64BENCH,SMOL_TOKEN,n=(\d+),id=(\d+),.*,hex=([0-9a-f]*)')


def live_capture(proc, log_path: Path, marker: bytes, first_token_timeout: float, total_cap: float,
                 new_tokens: int = 32) -> bytes:
    """Stream the debug channel to log_path as it arrives (a killed run keeps its lines), decode each
    token's bytes to text live, and size the deadline from the measured token times instead of a fixed
    timeout: each token may take up to 3x the slowest wall interval seen so far (min 120 s)."""
    start = time.monotonic()
    data = bytearray()
    pending = b''
    text = bytearray()
    last_tok = None
    slowest = 0.0
    deadline = start + first_token_timeout
    hard = start + total_cap
    with log_path.open('wb') as log:
        while time.monotonic() < min(deadline, hard):
            ready, _, _ = select.select([proc.stdout.fileno()], [], [], 0.25)
            if not ready:
                if proc.poll() is not None:
                    break
                continue
            chunk = os.read(proc.stdout.fileno(), 65536)
            if not chunk:
                break
            data.extend(chunk)
            log.write(chunk); log.flush()
            pending += chunk
            *lines, pending = pending.split(b'\n')
            for raw in lines:
                line = raw.decode('utf-8', errors='replace').rstrip('\r')
                m = PIECE_RE.search(line)
                if m:
                    text.extend(bytes.fromhex(m.group(3)))
                m = TOK_RE.search(line)
                now = time.monotonic()
                if m:
                    i, dt = int(m.group(1)), int(m.group(5))
                    wall = now - (last_tok if last_tok is not None else start)
                    if last_tok is not None:
                        slowest = max(slowest, wall)
                    else:
                        slowest = max(dt / TICKS_PER_SECOND, 1.0)
                    last_tok = now
                    deadline = now + max(120.0, 3.0 * slowest)
                    print(f'[tok {i:2d}] id={m.group(2)} dt={dt / TICKS_PER_SECOND * 1000:.0f} ms '
                          f'wall={wall:.1f}s | {text.decode("utf-8", errors="replace")!r}', flush=True)
                else:
                    sys.stdout.write(line + '\n'); sys.stdout.flush()
                if marker in raw:
                    return bytes(data)
    return bytes(data)


def stage(session, port, image: Path, out: Path, marker: bytes, timeout: int, *,
          fetch_sram: bool, total_cap: int = 3000) -> bytes:
    cp = live.deployer_cmd(port, ['upload', '--reboot', '--save-type', 'sram', '--no-shadow', str(image)],
                           timeout=120)
    (out / f'{image.stem}-upload.log').write_text(cp.stdout + cp.stderr, encoding='utf-8')
    if cp.returncode:
        raise RuntimeError(f'ROM upload failed: {image}')
    session.record_rom(image)
    time.sleep(0.5)
    rebooted = session.reboot(timeout=5.0)
    (out / f'{image.stem}-reboot.txt').write_text(f'firmware_reboot_ok={rebooted}\n', encoding='utf-8')
    if not rebooted:
        raise RuntimeError(f'{image.stem}: firmware reboot got no AUX reply (power cycle needed)')
    time.sleep(1.5)
    proc = live.debug_process_bytes(port, cwd=out)
    try:
        if fetch_sram:
            payload = live_capture(proc, out / f'{image.stem}-guest.log', marker, timeout, total_cap)
        else:
            payload = capture(proc, timeout, marker)
    finally:
        live.terminate_child(proc)
    if not fetch_sram:
        (out / f'{image.stem}-guest.log').write_bytes(payload)
    if fetch_sram:
        cp = live.deployer_cmd(port, ['download', 'save', str(out / 'sram.bin')], timeout=60)
        (out / 'sram-download.log').write_text(cp.stdout + cp.stderr, encoding='utf-8')
    return payload


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', choices=('verify', 'decode', 'both'), required=True)
    ap.add_argument('--verify-rom', type=Path)
    ap.add_argument('--rom', type=Path)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--timeout', type=int, default=1200,
                    help='decode stage: seconds allowed until the first token line (later tokens are sized from measured times)')
    ap.add_argument('--total-cap', type=int, default=3000, help='decode stage: hard wall limit in seconds')
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    result = {'stage': args.stage, 'passed': False}
    try:
        with sc64_session('Falcon W8 raw SD physical run', wait_timeout=0, hold_timeout=args.timeout + args.total_cap + 300,
                          preflight_ping=True, teardown_reboot=True) as session:
            ftdi, serial = live.discover_ports()
            if len(ftdi) != 1 or not serial:
                raise RuntimeError(f'expected one FTDI and serial port; got {ftdi}/{serial}')
            port = ftdi[0]
            if args.stage in ('verify', 'both'):
                v = args.verify_rom.resolve(); require_rom_status(v)
                result['verify_rom_sha256'] = sha256(v)
                payload = stage(session, port, v, out, b'T64BENCH,FALCON_SD_DONE,', 600, fetch_sram=False)
                result['verify_terminal'] = [l for l in payload.decode(errors='replace').splitlines()
                                             if 'FALCON_SD_' in l][-6:]
                verify_bank_capture(payload, lba=LBA, sectors=SECTORS, bank_sha=BANK_SHA)
                result['verify_passed'] = True
            if args.stage in ('decode', 'both'):
                r = args.rom.resolve(); require_rom_status(r)
                result['rom_sha256'] = sha256(r)
                payload = stage(session, port, r, out, b'T64BENCH,SMOL_RUN_DONE,', args.timeout, fetch_sram=True,
                                total_cap=args.total_cap)
                result['decode_done'] = b'T64BENCH,SMOL_RUN_DONE,1' in payload
            result['passed'] = True
            session.record_result('OK')
    finally:
        (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
