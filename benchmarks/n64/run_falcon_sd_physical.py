#!/usr/bin/env python3
"""Reverify the Falcon SD extent, then compare physical token ids/logit CRCs to expected rows."""
import argparse
import hashlib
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

DEPLOYER = ROOT / 'dist/summercart64_payload/host-tools/sc64deployer'
TOKEN = re.compile(r'T64BENCH,FALCON_TOKEN,n=(\d+),id=(\d+),logits_crc=([0-9a-fA-F]{8})')
LAYER = re.compile(r'T64BENCH,FALCON_LAYER_CRC,token=(\d+),layer=(\d+),op=(\w+),crc=([0-9a-fA-F]{8})')


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def capture(proc: subprocess.Popen[bytes], timeout: int, marker: bytes) -> bytes:
    data = bytearray()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        marker_pos = data.find(marker)
        if marker_pos >= 0 and b'\n' in data[marker_pos:]:
            break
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


def expected_rows(path: Path) -> list[tuple[int, int, str]]:
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        if line.strip():
            fields = line.split()
            if len(fields) != 3:
                raise ValueError('expected rows use: index token_id logits_crc')
            rows.append((int(fields[0]), int(fields[1]), fields[2].lower()))
    if len(rows) not in (2, 32, 128) or [x[0] for x in rows] != list(range(len(rows))):
        raise ValueError('expected exactly 2, 32 or 128 consecutive oracle rows')
    return rows


def verify_bank_capture(payload: bytes, *, lba: int, sectors: int, bank_sha: str) -> None:
    """Require one complete, ordered verifier transcript before the decoder upload."""
    # Ignore an incomplete final transport line; it cannot authenticate
    # the terminal marker. Debug transport may translate LF to CRLF.
    lines = [line.removesuffix(b'\r') for line in payload.split(b'\n')[:-1]]
    prefix = b'T64BENCH,FALCON_SD_'
    markers = (b'VERIFY_START,', b'EXTENT,', b'SHA256,', b'DONE,')
    expected = (
        rb'VERIFY_START,build=[^,\r\n]+,lba=' + str(lba).encode() +
        rb',bytes=' + str(sectors * 512).encode(),
        re.escape(f'EXTENT,index=0,lba={lba},sectors={sectors}'.encode()),
        re.escape(f'SHA256,{bank_sha}'.encode()),
        rb'DONE,sha_match=1,release=0,reopen=0',
    )
    selected = []
    for line in lines:
        if not line.startswith(prefix):
            continue
        row = line[len(prefix):]
        if row.startswith(b'VERIFY_ERROR,'):
            raise RuntimeError('raw Falcon bank verifier reported an error; decoder withheld')
        if row.startswith(markers):
            selected.append(row)
    if len(selected) != len(expected) or any(
        not re.fullmatch(pattern, row) for pattern, row in zip(expected, selected)
    ):
        raise RuntimeError('raw Falcon bank extent/SHA precheck failed; decoder withheld')


def run(args: argparse.Namespace) -> int:
    if not 1 <= args.timeout <= 2700:
        raise ValueError('timeout must be between 1 and 2700 seconds (3300 second lease maximum)')
    build, rom, verify = args.build.resolve(), args.rom.resolve(), args.verify_rom.resolve()
    meta = json.loads((build / 'manifest.json').read_text(encoding='utf-8'))
    rows = expected_rows(args.expected)
    total_rows = len(rows)
    if args.tokens:
        if not 1 <= args.tokens <= total_rows:
            raise ValueError('--tokens must be between 1 and the expected row count')
        rows = rows[:args.tokens]
    pack = meta['pack']; bank = meta['bank']; layout = meta['engram_layout']
    extents = layout['sector_extents']
    if extents != [[9400000, layout['sectors_needed']]] or bank['bytes'] != layout['sectors_needed'] * 512:
        raise ValueError('Falcon manifest extent/sector geometry rejected')
    pack_path, bank_path = build / pack['path'], build / bank['path']
    if (pack_path.stat().st_size != pack['bytes'] or sha256(pack_path) != pack['sha256'] or
        bank_path.stat().st_size != bank['bytes'] or sha256(bank_path) != bank['sha256']):
        raise ValueError('Falcon pack/bank does not match the build manifest')
    require_rom_status(rom); require_rom_status(verify)
    result = {'passed': False, 'tokens_expected': len(rows), 'tokens_total': total_rows,
              'extent': extents, 'pack_sha256': pack['sha256'], 'bank_sha256': bank['sha256']}
    with sc64_session('Falcon raw SD bank precheck and sustained decode', wait_timeout=3600,
                      hold_timeout=args.timeout + 600, preflight_ping=True, teardown_reboot=True) as session:
        ftdi, serial = live.discover_ports()
        if len(ftdi) != 1 or not serial:
            raise RuntimeError(f'expected one FTDI and serial port; got {ftdi}/{serial}')
        port = ftdi[0]
        for image in (verify, rom):
            cp = live.deployer_cmd(port, ['upload', '--reboot', '--save-type', 'sram',
                                          '--no-shadow', str(image)], timeout=120)
            (args.output / f'{image.stem}-upload.log').write_text(cp.stdout + cp.stderr, encoding='utf-8')
            if cp.returncode:
                raise RuntimeError(f'ROM upload failed: {image}')
            session.record_rom(image)
            info = live.deployer_cmd(port, ['info'], timeout=30)
            (args.output / f'{image.stem}-info.log').write_text(info.stdout + info.stderr, encoding='utf-8')
            if info.returncode:
                raise RuntimeError(f'{image.stem}: post-upload SC64 info failed')
            # sc64deployer's upload --reboot needs a guest that speaks the AUX protocol;
            # when the console is wedged or left without one it prints "no response for
            # [Halt]/[Reboot] AUX message" and the new ROM never boots.  The SC64 firmware
            # reboot below does not depend on the guest.
            time.sleep(0.5)
            rebooted = session.reboot(timeout=5.0)
            (args.output / f'{image.stem}-reboot.txt').write_text(f'firmware_reboot_ok={rebooted}\n', encoding='utf-8')
            if not rebooted:
                raise RuntimeError(f'{image.stem}: firmware reboot got no AUX reply; console did not restart '
                                   '(power cycle needed) before capture')
            time.sleep(1.5)
            proc = live.debug_process_bytes(port, cwd=args.output)
            try:
                marker = b'T64BENCH,FALCON_SD_DONE,' if image == verify else b'T64BENCH,SMOL_RUN_DONE,1'
                if image == rom and len(rows) < total_rows:
                    marker = f'T64BENCH,FALCON_TOKEN,n={len(rows) - 1},'.encode()
                payload = capture(proc, args.timeout, marker)
            finally:
                live.terminate_child(proc)
            (args.output / f'{image.stem}-guest.log').write_bytes(payload)
            text = payload.decode('utf-8', errors='replace')
            if image == verify:
                lba, sectors = extents[0]
                verify_bank_capture(payload, lba=lba, sectors=sectors, bank_sha=bank['sha256'])
                continue
            got = [(int(n), int(i), c.lower()) for n, i, c in TOKEN.findall(text)]
            if args.layer_expected:
                want_layers = [line.split() for line in args.layer_expected.read_text(encoding='utf-8').splitlines() if line.strip()]
                got_layers = [list(row) for row in LAYER.findall(text)]
                if got_layers != want_layers:
                    first = next((i for i, (a, b) in enumerate(zip(got_layers, want_layers)) if a != b),
                                 min(len(got_layers), len(want_layers)))
                    actual = got_layers[first] if first < len(got_layers) else None
                    expected = want_layers[first] if first < len(want_layers) else None
                    raise RuntimeError(f'first layer CRC divergence row={first} got={actual} expected={expected}')
            if len(got) < len(rows) or got[:len(rows)] != rows:
                first = next((i for i, (g, r) in enumerate(zip(got, rows)) if g != r), min(len(got), len(rows)))
                raise RuntimeError(f'Falcon token/CRC mismatch or truncation: got {len(got)}/{len(rows)} rows, '
                                   f'first divergence at token {first}')
            if len(rows) == total_rows and 'T64BENCH,SMOL_RUN_DONE,1' not in text:
                raise RuntimeError('Falcon ROM did not report successful completion')
            result['passed'] = True
            result['tokens'] = got[:len(rows)]
            session.record_result('OK')
    (args.output / 'result.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(f'PASS: {len(rows)} Falcon token ids and logits CRCs match expected reference')
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--build', type=Path, required=True)
    ap.add_argument('--rom', type=Path, required=True)
    ap.add_argument('--verify-rom', type=Path, required=True)
    ap.add_argument('--expected', type=Path, required=True)
    ap.add_argument('--layer-expected', type=Path, help='host layer CRC trace for first three tokens')
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--timeout', type=int, default=1200)
    ap.add_argument('--tokens', type=int, default=0,
                    help='compare only the first N expected rows and stop capture after token N (0 = all)')
    args = ap.parse_args()
    # Claim the output directory before validation so preflight errors get a
    # result as well. Never touch an existing run, including its result.json.
    args.output.mkdir(parents=True, exist_ok=False)
    try:
        return run(args)
    except Exception as exc:
        if args.output.is_dir():
            (args.output / 'result.json').write_text(json.dumps(
                {'passed': False, 'error': f'{type(exc).__name__}: {exc}'}, indent=2) + '\n', encoding='utf-8')
        raise


if __name__ == '__main__':
    raise SystemExit(main())
