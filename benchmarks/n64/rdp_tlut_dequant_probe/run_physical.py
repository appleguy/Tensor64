#!/usr/bin/env python3
"""Capture the TLUT probe under the SC64 lease."""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts'))
import sc64_live as live
from sc64_lock import sc64_session, require_rom_status


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    rom = Path(__file__).with_name('rdp_tlut_dequant_probe.z64')
    require_rom_status(rom)
    args.output.mkdir(parents=True, exist_ok=False)
    live.guard()
    with sc64_session('rdp-tlut', wait_timeout=3600, hold_timeout=600,
                      preflight_ping=True, teardown_reboot=True) as session:
        port = live.choose_port()
        upload = live.deployer_cmd(port, ['upload', '--reboot', '--save-type', 'sram',
                                          '--no-shadow', str(rom)], timeout=30)
        (args.output / 'upload.log').write_text(upload.stdout + upload.stderr)
        if upload.returncode:
            raise RuntimeError('TLUT upload failed')
        session.record_rom(rom)
        proc = live.debug_process_bytes(port, cwd=args.output)
        try:
            sys.path.insert(0, str(ROOT / 'benchmarks' / 'n64'))
            from run_falcon_sd_physical import capture
            data = capture(proc, 60, b'T64TLUT,END,')
        finally:
            live.terminate_child(proc)
        (args.output / 'capture.log').write_bytes(data)
        if b'T64TLUT,END,' not in data:
            raise RuntimeError('TLUT END missing')
    return subprocess.call([sys.executable, str(rom.with_name('tlut_table.py')),
                            str(args.output / 'capture.log')])


if __name__ == '__main__':
    raise SystemExit(main())
