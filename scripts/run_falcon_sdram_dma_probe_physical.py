#!/usr/bin/env python3
"""Physical run of benchmarks/n64/falcon_sdram_dma_probe (read-only: cart SDRAM DMA + raw SD reads)."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'benchmarks/n64')]
from sc64_lock import sc64_session, require_rom_status
import sc64_live as live
from run_falcon_w8_raw_physical import stage, sha256


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--rom', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--timeout', type=int, default=300)
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    result = {'passed': False}
    try:
        with sc64_session('Falcon SDRAM DMA probe', wait_timeout=0, hold_timeout=args.timeout + 300,
                          preflight_ping=True, teardown_reboot=True) as session:
            ftdi, serial = live.discover_ports()
            if len(ftdi) != 1 or not serial:
                raise RuntimeError(f'expected one FTDI and serial port; got {ftdi}/{serial}')
            r = args.rom.resolve(); require_rom_status(r)
            result['rom_sha256'] = sha256(r)
            payload = stage(session, ftdi[0], r, out, b'T64BENCH,SDRAM_PROBE_DONE,', args.timeout, fetch_sram=False)
            lines = [l for l in payload.decode(errors='replace').splitlines() if 'T64BENCH,SD' in l or 'ERROR' in l]
            (out / 'probe.lines').write_text('\n'.join(lines) + '\n')
            result['done'] = b'SDRAM_PROBE_DONE,pass=1' in payload
            result['passed'] = True
            session.record_result('OK')
    finally:
        (out / 'result.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
