"""Read-only full native mapping under the exclusive hardware session."""
import json
import os
from pathlib import Path
import struct
import subprocess

import run_q8_capture as capture
import sc64_hold
import sc64_live
import sc64_lock
import tinybrain_v8_hw as hw


def run(out):
    out = Path(out)
    who = os.environ.get("T64_SC64_RESERVATION_NAME")
    mapper = Path('/Users/tech/T64-build/sc64-map-full-20261228/sc64-map-band')
    if not who or not out.is_absolute() or Path.cwd().resolve() != hw.OPERATOR.resolve():
        raise ValueError('expected Mac operator directory and reservation')
    if not any(r['who'] == who for r in sc64_lock.live_reservations()):
        raise ValueError('reservation is not live')
    if subprocess.check_output(['zhash', str(mapper)], timeout=60).split()[0].decode() != '6ae1afb898e4e30e457bcf6e1c10f0d67b057bfb5241637d26d2a67304b72ac1':
        raise ValueError('mapper digest mismatch')
    sc64_live.guard()
    out.mkdir(exist_ok=False)
    record = {'status': 'incomplete', 'phase': 'precheck'}
    def checkpoint(**kwargs):
        record.update(kwargs)
        pending = out / 'map.pending'
        pending.write_text(json.dumps(record, indent=2) + '\n')
        pending.replace(out / 'map.json')
    def identity(locked, name):
        with (out / (name + '.log')).open('xb') as log:
            with sc64_live.RawSC64Serial(locked.port, timeout=10) as link:
                wire = capture.Wire(link, log, 'idle')
                link.resync()
                if wire.exchange(b'v') != b'SCv2' or struct.unpack('>HHI', wire.exchange(b'V')) != hw.FIRMWARE:
                    raise ValueError('device identity mismatch')
                size, expected = capture.IMAGES['idle']
                if capture.digest(wire.read_range(0, size)) != expected:
                    raise ValueError('idle image mismatch')
                mapping = capture.overlap_admission(wire)
                if wire.state() != hw.SRAM:
                    raise ValueError('configuration or SRAM mismatch')
                return mapping
    checkpoint()
    try:
        with sc64_hold.admission(timeout=0, path=hw.HOLD):
            sc64_hold.require_console_hold('full native map', hw.HOLD)
            with sc64_lock.sc64_session('full native map', wait_timeout=2, hold_timeout=3600, preflight_ping=False, teardown_reboot=False) as locked:
                if locked.port != hw.PORT or not any(r['who'] == who for r in sc64_lock.live_reservations()):
                    raise ValueError('unexpected port or expired reservation')
                before = identity(locked, 'precheck')
                checkpoint(phase='mapping', before=before)
                proc = subprocess.run([str(mapper), '--port', hw.URI, 'map', hw.TARGET, str(hw.NATIVE['bytes']), '0'], input=b'y\n', capture_output=True, timeout=1800)
                (out / 'map.stdout').write_bytes(proc.stdout)
                (out / 'map.stderr').write_bytes(proc.stderr)
                if proc.returncode or proc.stderr or b'{' not in proc.stdout:
                    raise ValueError('mapper failed or release unconfirmed')
                mapping = json.loads(proc.stdout[proc.stdout.index(b'{'):])
                if mapping.get('released') is not True or mapping.get('bytes') != hw.NATIVE['bytes'] or mapping.get('sector') != 0 or mapping.get('zhash') != hw.NATIVE['zhash'] or mapping.get('runs') != [[15668224, 467552]]:
                    raise ValueError('native mapping or digest mismatch')
                checkpoint(phase='postcheck', mapping=mapping)
                after = identity(locked, 'postcheck')
                if before != after:
                    raise ValueError('post-operation identity changed')
                checkpoint(status='complete', phase='done', after=after)
    except BaseException as exc:
        checkpoint(status='failed', error=f'{type(exc).__name__}: {exc}')
        raise
    return record


# Author: tensor64-hw, Codex GPT-6, session 01a2b8a5-0c9c-7ba2-bf14-55eac02f9eb0.
