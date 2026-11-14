#!/usr/bin/env python3
"""Verify staged ROM, compiled source, identity and build receipt consistency.

This verifies artifacts, not chronology, hardware behavior or capture readiness.
"""
import hashlib
import json
from pathlib import Path
import re
import sys

SOURCE = 'g5l2/source/benchmarks/n64/e2e_decoder_v1'
NAMES = {'main.c', 'x5v6_ring_sched.h', 'x5v6_chain.h', 'e2e_core.c', 'e2e_core.h'}
HEADERS = {'probe.h', 'producer.h', 'chain_bridge.h', 'wire.h'}
HEX = re.compile(r'[0-9a-f]{64}\Z')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def verify(root):
    root = Path(root)
    receipt = json.loads((root / 'telemetry-build.json').read_text())
    lever = json.loads((root / 'lever9-build.json').read_text())
    manifest = json.loads((root / 'g5l2/manifest.json').read_text())
    alias = json.loads((root / 'g5l2/icache_alias_check.txt').read_text())
    arm, mode, build_id = (receipt[k] for k in ('arm', 'mode', 'build_id'))
    if arm not in ('A', 'B') or mode not in ('null', 'stamp') or not HEX.fullmatch(build_id):
        raise ValueError('identity format')
    if receipt.get('capture_ready') is not False or receipt.get('experimental') is not True:
        raise ValueError('experimental status')
    if lever['enabled'] != (arm == 'B') or alias.get('any_overlap') is not False:
        raise ValueError('schedule or I-cache guard')
    if 'identity_inputs' in receipt:
        identity = receipt['identity_inputs']
        encoded = json.dumps(identity, sort_keys=True, separators=(',', ':')).encode()
        if (not isinstance(identity, dict) or identity.get('schema') != 'lever9-telemetry-identity-v2' or
                not HEX.fullmatch(identity.get('nonce', '')) or identity.get('arm') != arm or
                identity.get('mode') != mode or identity.get('toolchain') != receipt['toolchain'] or
                hashlib.sha256(encoded).hexdigest() != build_id or 'manifest_sha256' not in receipt):
            raise ValueError('identity preimage mismatch')
        if 'whole_run_heartbeat' in receipt or 'whole_run_heartbeat' in identity:
            enabled = receipt.get('whole_run_heartbeat')
            if type(enabled) is not bool or identity.get('whole_run_heartbeat') is not enabled:
                raise ValueError('heartbeat identity mismatch')
        assets = identity.get('rom_assets')
        if not isinstance(assets, dict) or not assets:
            raise ValueError('missing identity assets')
        fsroot = root / 'g5l2/build/obj/fsroot'
        for name, pin in assets.items():
            relative = Path(name)
            if relative.is_absolute() or '..' in relative.parts or not HEX.fullmatch(pin) or digest(fsroot / relative) != pin:
                raise ValueError('identity asset mismatch: ' + name)
        instrumentation = identity.get('instrumentation')
        if not isinstance(instrumentation, dict) or any(instrumentation.get(name) != pin
                for name, pin in {**receipt['header_sha256'], **receipt['stager_sha256']}.items()):
            raise ValueError('identity instrumentation mismatch')
    if 'manifest_sha256' in receipt and (digest(root / 'g5l2/manifest.json') != receipt['manifest_sha256'] or
                                           manifest.get('build_inputs_sha256') != receipt.get('build_inputs_sha256')):
        raise ValueError('manifest or input pin mismatch')
    if receipt['toolchain'] != manifest['toolchain'] or receipt['build_command'] != manifest['build_command']:
        raise ValueError('toolchain or build-command mismatch')
    sources, headers = lever['compiled_source_sha256'], receipt['header_sha256']
    if set(sources) != NAMES or set(headers) != HEADERS:
        raise ValueError('source set')
    for name, expected in {**sources, **headers}.items():
        if not HEX.fullmatch(expected) or digest(root / SOURCE / name) != expected:
            raise ValueError('source mismatch: ' + name)
    rom = root / 'g5l2/x5v6_g5l2.z64'
    if receipt['rom_sha256'] != lever['rom_sha256'] or digest(rom) != receipt['rom_sha256']:
        raise ValueError('ROM mismatch')
    needle = f'L9IDENT,id={build_id},arm={arm},mode={mode}'.encode()
    rom_bytes = rom.read_bytes()
    if needle not in rom_bytes:
        raise ValueError('ROM missing identity')
    if receipt.get('whole_run_heartbeat') is True and b'L9HB,version=1,id=' not in rom_bytes:
        raise ValueError('ROM missing heartbeat')
    return {'arm': arm, 'mode': mode, 'build_id': build_id, 'rom_sha256': receipt['rom_sha256']}

if __name__ == '__main__':
    if len(sys.argv) < 2:
        raise SystemExit('at least one staged build path is required')
    for path in sys.argv[1:]:
        print(json.dumps(verify(path), sort_keys=True))
