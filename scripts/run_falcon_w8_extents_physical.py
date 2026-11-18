#!/usr/bin/env python3
"""Physical Falcon W8 extent map: read-only guest ROM walks the FAT chain of /t64/falcon-w8.bank.

One new output directory per run. On success writes the extent manifest beside the bank
(extents.json) and into the output dir. The guest sends SD DEINIT before it finishes.
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'benchmarks/n64')]
from sc64_lock import sc64_session, require_rom_status
import sc64_live as live
from run_falcon_w8_raw_physical import stage

BANK_DIR = Path('/Volumes/NVM/Tensor64-Private/results/falcon-w8/bank')
BANK_BYTES, BANK_SECTORS = 103346176, 201848
BANK_SHA = 'ecfc7e7a194890e285d998e91f613cf255030f928fbdf213db115cba9c8cb0a1'


def parse(text: str) -> dict:
    kv = lambda line: dict(p.split('=', 1) for p in line.split(',')[2:] if '=' in p)
    extents, vol, fil, done = [], {}, {}, {}
    for line in text.splitlines():
        if ',FALCON_SD_EXTENT,' in line:
            e = kv(line[line.index('T64BENCH'):]); extents.append({'index': int(e['index']), 'lba': int(e['lba']), 'sectors': int(e['sectors'])})
        elif ',FALCON_EXTENT_VOLUME,' in line:
            vol = {k: int(v) for k, v in kv(line[line.index('T64BENCH'):]).items()}
        elif ',FALCON_EXTENT_FILE,' in line:
            fil = {k: int(v) for k, v in kv(line[line.index('T64BENCH'):]).items()}
        elif ',FALCON_EXTENT_DONE,' in line:
            done = {k: int(v) for k, v in kv(line[line.index('T64BENCH'):]).items()}
    return {'extents': extents, 'volume': vol, 'file': fil, 'done': done}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rom', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--timeout', type=int, default=120)
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    res = {'passed': False}
    try:
        with sc64_session('Falcon W8 extent map', wait_timeout=0, hold_timeout=args.timeout * 2 + 120,
                          preflight_ping=True, teardown_reboot=True) as session:
            ftdi, _ = live.discover_ports()
            if len(ftdi) != 1:
                raise RuntimeError(f'expected one FTDI port; got {ftdi}')
            rom = args.rom.resolve(); require_rom_status(rom)
            res['rom_sha256'] = hashlib.sha256(rom.read_bytes()).hexdigest()
            payload = stage(session, ftdi[0], rom, out, b'T64BENCH,FALCON_EXTENT_DONE,', args.timeout, fetch_sram=False)
            p = parse(payload.decode(errors='replace'))
            res.update(p)
            ex = p['extents']
            ok = (p['done'].get('ok') == 1 and p['file'].get('bytes') == BANK_BYTES and ex
                  and sum(e['sectors'] for e in ex) == BANK_SECTORS and [e['index'] for e in ex] == list(range(len(ex))))
            res['passed'] = bool(ok)
            session.record_result('OK' if ok else 'FAIL')
    finally:
        (out / 'result.json').write_text(json.dumps(res, indent=2) + '\n', encoding='utf-8')
    if res['passed']:
        man = {'bank_path_on_card': '/t64/falcon-w8.bank', 'bank_bytes': BANK_BYTES, 'bank_sha256': BANK_SHA,
               'sector_bytes': 512, 'sectors': BANK_SECTORS, 'volume': res['volume'], 'extents': res['extents'],
               'source': str(out), 'extent_rom_sha256': res['rom_sha256']}
        text = json.dumps(man, indent=2) + '\n'
        (out / 'extents.json').write_text(text, encoding='utf-8')
        (BANK_DIR / 'extents.json').write_text(text, encoding='utf-8')
    print(json.dumps(res, indent=2))
    return 0 if res['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
