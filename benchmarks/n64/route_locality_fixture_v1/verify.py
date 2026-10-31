#!/usr/bin/env python3
"""Offline verifier for HOST build identity, guest results and readback."""
import argparse
import hashlib
import importlib.util
import json
import re
import struct
from pathlib import Path


def sha(data):
    return hashlib.sha256(data).hexdigest()


def need(ok, message):
    if not ok:
        raise ValueError(message)


def validate_capture(raw, manifest):
    cap_len = manifest['capture_bytes']
    need(len(raw) >= cap_len, 'capture too short')
    raw = raw[:cap_len]
    header = struct.unpack_from('>16I', raw, 0)
    need(header[0] == 0x51364931 and header[1] == 1 and header[2] == cap_len and
         header[3] == 4 and header[4] == 1, 'capture header/mode count')
    need(raw[456:520].decode('ascii', errors='replace') == manifest['build_id'], 'capture build id')
    boot = struct.unpack_from('>45I', raw, 64)
    end = struct.unpack_from('>45I', raw, 244)
    need(tuple(boot[35:39]) == tuple(end[35:39]), 'PI state did not restore')
    if manifest['build_mode'] == 'physical_full_1200_tiles':
        need(tuple(boot[35:39]) == (64, 18, 7, 3), 'unexpected physical boot PI state')
    rows = []
    for mode in range(4):
        values = struct.unpack_from('>216I', raw, 520 + mode * 864)
        expected = manifest['expected'][str(mode)]
        need(values[0] == mode and values[7] == mode and
             '%08x' % values[3] == expected['trace_hash'] and
             '%08x' % values[23] == expected['output_hash'], 'capture trace/oracle row')
        need(values[16] == expected['tiles'] and values[17] == expected['bytes'] and
             values[21] == expected['tiles'] and values[22] == 0, 'capture work count/error row')
        rows.append({'mode': mode, 'start': values[10], 'end': values[11],
                     'trace_hash': '%08x' % values[3], 'output_hash': '%08x' % values[23],
                     'pi_tiles': values[16], 'rsp_tiles': values[21]})
    return {'sha256': sha(raw), 'bytes': len(raw), 'rows': rows}


def verify(build, guest_log=None, rom_readback=None, capture_file=None):
    build = Path(build).resolve()
    manifest = json.loads((build / 'manifest.json').read_text())
    fixture = json.loads((build / 'fixture_manifest.json').read_text())
    spec = importlib.util.spec_from_file_location('route_fixture', Path(__file__).with_name('fixture.py'))
    fixture_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture_module)
    fixture_module.validate(fixture)
    rom = (build / 'route_locality.z64').read_bytes()
    payload = (build / 'tile_payload.bin').read_bytes()
    need(manifest['schema'] == 'tensor64-route-locality-build-v1', 'build schema')
    root = Path(__file__).resolve().parents[3]
    pins = manifest['source_pins']
    need(sha(json.dumps({'source_pins': pins, 'build_mode': manifest['build_mode']},
                        sort_keys=True).encode()) == manifest['build_id'], 'source build id')
    for rel, digest in pins.items():
        need((root / rel).is_file() and sha((root / rel).read_bytes()) == digest,
             'source pin mismatch: ' + rel)
    need(manifest['domain'] == 'HOST' and manifest['data_status'] == 'UNCLEAN', 'evidence labels')
    need(len(rom) == 0x1000000 and sha(rom) == manifest['rom_sha256'], 'ROM identity/size')
    need(len(payload) == 1200 * 8192 and sha(payload) == manifest['payload_sha256'], 'payload identity/size')
    need(sha((build / 'fixture_manifest.json').read_bytes()) == manifest['fixture_manifest_sha256'], 'fixture manifest hash')
    lo, hi = fixture['reserved'][0]
    need((lo, hi) == (0x200000, 0x202000), 'mutable capture range')
    start = manifest['tile_payload_offset']
    need(rom[start:start + len(payload)] == payload and start + len(payload) <= len(rom), 'ROM payload layout')
    need(start == 0x300000 and len(fixture['tiles']) == 1200, 'fixture layout/count')
    result = {'schema': 'tensor64-route-locality-verification-v1', 'domain': 'HOST',
              'build_mode': manifest['build_mode'], 'build_id': manifest['build_id'],
              'rom_sha256': manifest['rom_sha256'], 'tile_payload_sha256': manifest['payload_sha256'],
              'tiles_in_rom': 1200, 'unique_bytes': len(payload), 'guest_rows': None,
              'capture': None, 'rom_readback': None}
    if capture_file is not None:
        capture = validate_capture(Path(capture_file).read_bytes(), manifest)
        capture['evidence_class'] = 'EMU' if manifest['build_mode'].startswith('ares_') else 'UNCLASSIFIED_CAPTURE'
        result['capture'] = capture
        if manifest['build_mode'].startswith('ares_'):
            result['domain'] = 'EMU'
    if rom_readback is not None:
        back = Path(rom_readback).read_bytes()
        need(len(back) == len(rom), 'ROM readback size')
        need(back[:lo] == rom[:lo] and back[hi:] == rom[hi:], 'ROM differs outside mutable capture range')
        raw = validate_capture(back[lo:lo + manifest['capture_bytes']], manifest)
        raw['evidence_class'] = 'PHYS_CAPTURE_CANDIDATE'
        result['capture'] = raw
        result['rom_readback'] = {'sha256': sha(back), 'evidence_class': 'PHYS_READBACK_ONLY',
                                  'equal_outside_mutable_capture': True}
    if guest_log is not None:
        text = Path(guest_log).read_text(errors='replace')
        start_line = next((x for x in text.splitlines() if x.startswith('T64RLP,START,')), None)
        done_line = next((x for x in text.splitlines() if x.startswith('T64RLP,DONE,')), None)
        need(start_line and ('build=' + manifest['build_id']) in start_line, 'guest START/build id')
        need(done_line and ('build=' + manifest['build_id']) in done_line, 'guest DONE/build id')
        fields = dict(re.findall(r'([a-z_]+)=([^, ]+)', done_line))
        need(fields.get('complete') == '1' and fields.get('cases') == '4' and
             fields.get('errors') == '0' and fields.get('saved') == '1' and fields.get('restore') == '1',
             'guest completion, capture or PI restore')
        rows = {}
        for line in text.splitlines():
            if not line.startswith('T64RLP,ROW,'):
                continue
            f = dict(re.findall(r'([a-z_]+)=([^, ]+)', line))
            mode = f.get('mode')
            need(mode in manifest['expected'] and mode not in rows, 'duplicate/invalid guest mode')
            expected = manifest['expected'][mode]
            need(f.get('route_hash') == expected['trace_hash'] and
                 f.get('output_hash') == expected['output_hash'], 'guest trace/oracle hash')
            count = str(expected['tiles'])
            need(f.get('pi_tiles') == count and f.get('rsp_tiles') == count and f.get('ok') == '1',
                 'guest work count or tile correctness')
            rows[mode] = f
        need(set(rows) == {'0', '1', '2', '3'}, 'missing guest modes')
        result['guest_rows'] = [{'mode': int(k), **rows[k]} for k in sorted(rows)]
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--build', type=Path, required=True)
    ap.add_argument('--guest-log', type=Path)
    ap.add_argument('--rom-readback', type=Path)
    ap.add_argument('--capture', type=Path, help='raw capture or Ares SRAM image')
    ap.add_argument('--output', type=Path)
    args = ap.parse_args()
    result = verify(args.build, args.guest_log, args.rom_readback, args.capture)
    rendered = json.dumps(result, indent=2) + '\n'
    if args.output:
        out = args.output.resolve()
        if out.exists():
            raise SystemExit('create-only output already exists')
        out.write_text(rendered)
    print(rendered, end='')


if __name__ == '__main__':
    main()
