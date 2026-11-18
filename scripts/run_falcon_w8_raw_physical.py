#!/usr/bin/env python3
"""Physical Falcon W8 raw-SD run: bank verifier, then full-prompt decoder with SRAM tape download.

One new output directory per run. The decode stage only runs after the bank verifier
transcript passes verify_bank_capture for the manifest extent / 201,848 sectors.
"""
import argparse
import hashlib
import json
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


def stage(session, port, image: Path, out: Path, marker: bytes, timeout: int, *,
          fetch_sram: bool) -> bytes:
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
        payload = capture(proc, timeout, marker)
    finally:
        live.terminate_child(proc)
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
    ap.add_argument('--timeout', type=int, default=1500)
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    result = {'stage': args.stage, 'passed': False}
    try:
        with sc64_session('Falcon W8 raw SD physical run', wait_timeout=0, hold_timeout=args.timeout * 2 + 300,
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
                payload = stage(session, port, r, out, b'T64BENCH,SMOL_RUN_DONE,', args.timeout, fetch_sram=True)
                result['decode_done'] = b'T64BENCH,SMOL_RUN_DONE,1' in payload
            result['passed'] = True
            session.record_result('OK')
    finally:
        (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
