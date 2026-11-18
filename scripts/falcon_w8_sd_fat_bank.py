#!/usr/bin/env python3
"""Falcon W8 bank as an ordinary FAT file on the SC64 SD card (no raw LBA writes).

--stage inventory: read-only `sd ls /` (+ stat of entries, ls /t64).
--stage upload:    mkdir /t64 if absent, upload bank to /t64/falcon-w8.bank (refuses to
                   overwrite an existing file), download it back and compare SHA-256.
One new output directory per run; everything inside sc64_session.
"""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'scripts')]
from sc64_lock import sc64_session, park_console
import sc64_live as live

BANK = Path('/Volumes/NVM/Tensor64-Private/results/falcon-w8/bank/falcon-w8.bank')
MANIFEST = BANK.with_name('manifest.json')
DST_DIR, DST = '/t64', '/t64/falcon-w8.bank'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for blk in iter(lambda: f.read(1 << 22), b''):
            h.update(blk)
    return h.hexdigest()


def sd(port, out: Path, name: str, args: list[str], timeout: float = 120):
    live.guard()
    # The deployer asks "console is powered on ... Continue anyways? [y/N]"; the parked console
    # does not touch the card, so answer y on stdin.
    cp = subprocess.run([str(live.DEPLOYER), '-p', port, 'sd', *args], cwd=ROOT, text=True,
                        capture_output=True, input='y\n', timeout=timeout)
    (out / f'{name}.log').write_text(f'$ sd {" ".join(args)}\nrc={cp.returncode}\n{cp.stdout}\n{cp.stderr}',
                                     encoding='utf-8')
    return cp


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--stage', choices=('inventory', 'upload'), required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--timeout', type=int, default=900)
    ap.add_argument('--park-first', action='store_true',
                    help='upload the idle park ROM (never touches the SD card) and reboot before the stage')
    ap.add_argument('--deployer-reset', action='store_true',
                    help='run `sc64deployer reset` (volatile cart state, no firmware change) before the stage')
    args = ap.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    res = {'stage': args.stage, 'passed': False}
    try:
        with sc64_session(f'Falcon W8 SD FAT {args.stage}', wait_timeout=0, hold_timeout=args.timeout,
                          preflight_ping=True, teardown_reboot=True) as session:
            ftdi, serial = live.discover_ports()
            if len(ftdi) != 1:
                raise RuntimeError(f'expected one FTDI port; got {ftdi}')
            port = ftdi[0]
            if args.park_first:
                res['park_first'] = park_console(session.port)
                time.sleep(2)
            if args.deployer_reset:
                rs = live.deployer_cmd(port, ['reset'], timeout=30)
                (out / 'deployer-reset.log').write_text(f'rc={rs.returncode}\n{rs.stdout}\n{rs.stderr}', encoding='utf-8')
                res['deployer_reset_rc'] = rs.returncode
            if args.stage == 'inventory':
                ls = sd(port, out, 'ls-root', ['ls', '/'])
                res['ls_root_rc'] = ls.returncode
                res['ls_root'] = ls.stdout.splitlines()[:200]
                st = sd(port, out, 'stat-root', ['stat', '/'])
                res['stat_root'] = st.stdout.splitlines()[:40]
                t = sd(port, out, 'ls-t64', ['ls', DST_DIR])
                res['t64_present'] = t.returncode == 0
                res['ls_t64'] = t.stdout.splitlines()[:50]
                res['passed'] = ls.returncode == 0
            else:
                want = json.loads(MANIFEST.read_text())['bank']
                assert want['bytes'] == BANK.stat().st_size and want['sha256'].startswith('ecfc7e7a')
                t = sd(port, out, 'ls-t64', ['ls', DST_DIR])
                if t.returncode != 0:
                    mk = sd(port, out, 'mkdir', ['mkdir', DST_DIR])
                    if mk.returncode:
                        raise RuntimeError('mkdir /t64 failed')
                ex = sd(port, out, 'stat-dst', ['stat', DST])
                if ex.returncode == 0:
                    raise RuntimeError(f'{DST} already exists; not overwriting: {ex.stdout.strip()}')
                up = sd(port, out, 'upload', ['upload', str(BANK), DST], timeout=args.timeout)
                if up.returncode:
                    raise RuntimeError('upload failed')
                st = sd(port, out, 'stat-dst-after', ['stat', DST])
                res['stat_dst'] = st.stdout.splitlines()[:20]
                back = out / 'readback.bank'
                dl = sd(port, out, 'download', ['download', DST, str(back)], timeout=args.timeout)
                if dl.returncode:
                    raise RuntimeError('download failed')
                res['readback_bytes'] = back.stat().st_size
                res['readback_sha256'] = sha256(back)
                res['sha_match'] = res['readback_sha256'] == want['sha256']
                back.unlink()
                res['passed'] = res['sha_match']
            session.record_result('OK' if res['passed'] else 'FAIL')
    finally:
        (out / 'result.json').write_text(json.dumps(res, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(res, indent=2))
    return 0 if res['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
