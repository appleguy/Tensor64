"""One bounded, raw SC64 capture for the coordination probe."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import select
import sys
import time

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / 'scripts'))
import sc64_live
from sc64_lock import sc64_session, reserve_console, release_reservation, live_reservations
from verify import verify
from verify_cache import verify_cache
from verify_irq import verify_irq
from verify_crc import verify_crc


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--rom', type=Path, required=True)
    p.add_argument('--sha', required=True)
    p.add_argument('--out', type=Path, required=True)
    a = p.parse_args()
    if a.out.resolve().is_relative_to(ROOT) or hashlib.sha256(a.rom.read_bytes()).hexdigest() != a.sha:
        p.error('output inside checkout or ROM hash mismatch')
    a.out.mkdir(parents=True, exist_ok=False)
    receipt = {'rom_sha256': a.sha, 'status': 'started', 'clock_calibration': 'unknown',
               'console_identity': 'unknown', 'rom_readback': 'not performed'}
    reservation = 't-numerics-bench'
    reserved = False
    old_name = os.environ.get('T64_SC64_RESERVATION_NAME')
    try:
        sc64_live.guard()
        receipt['pin'] = sc64_live.pin_record()
        receipt['deployer_sha256'] = hashlib.sha256(sc64_live.DEPLOYER.read_bytes()).hexdigest()
        if any(r.get('who') == reservation for r in live_reservations()):
            raise RuntimeError('reservation name already in use')
        reserve_console(reservation, 31)
        reserved = True
        os.environ['T64_SC64_RESERVATION_NAME'] = reservation
        with (a.out / 'raw.log').open('xb') as raw:
            with sc64_session('numerics-coord', wait_timeout=1800, hold_timeout=120, preflight_ping=True, teardown_reboot=True):
                port = sc64_live.choose_port()
                receipt['port'] = port
                cp = sc64_live.deployer_cmd(port, ['upload', '--reboot', '--save-type', 'sram', '--no-shadow', str(a.rom)], timeout=30)
                (a.out / 'upload.log').write_text(cp.stdout + cp.stderr)
                if cp.returncode:
                    raise RuntimeError('upload failed')
                child = sc64_live.debug_process_bytes(port)
                try:
                    end = time.monotonic() + 70
                    buf = b''
                    while time.monotonic() < end:
                        ready, _, _ = select.select([child.stdout], [], [], .5)
                        if ready:
                            b = os.read(child.stdout.fileno(), 65536)
                            if not b: break
                            raw.write(b); raw.flush(); buf += b
                            if b'T64COORD,DONE,' in buf and b'\n' in buf.split(b'T64COORD,DONE,', 1)[1]: break
                            if len(buf) > 1000000: raise RuntimeError('oversize capture')
                        elif child.poll() is not None: break
                finally:
                    sc64_live.terminate_child(child)
        raw_bytes = (a.out / 'raw.log').read_bytes()
        verify_crc(raw_bytes)
        result = {'coord': verify(raw_bytes), 'cache_dma_4k': verify_cache(raw_bytes), 'request_to_sp_irq_handler': verify_irq(raw_bytes)}
        (a.out / 'verified.json').write_text(json.dumps(result, indent=2) + '\n')
        receipt['status'] = 'transcript_crc_verified'
    except Exception as exc:
        receipt['status'] = 'failed'; receipt['error'] = repr(exc)
        raise
    finally:
        if reserved:
            release_reservation(reservation)
        if old_name is None:
            os.environ.pop('T64_SC64_RESERVATION_NAME', None)
        else:
            os.environ['T64_SC64_RESERVATION_NAME'] = old_name
        (a.out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__': main()
