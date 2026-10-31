#!/usr/bin/env python3
"""Build a source-pinned 16 MiB HOST route-locality ROM and oracle."""
import argparse
import hashlib
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TOOL = Path('/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain')
PRIVATE = Path('/Volumes/NVM/Tensor64-Private/working/route-locality').resolve()
QI = ROOT / 'benchmarks/n64/q6_integrated_probe'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fnv(data):
    h = 2166136261
    for b in data:
        h = ((h ^ b) * 16777619) & 0xffffffff
    return h


def mix(h, v):
    for shift in (24, 16, 8, 0):
        h = ((h ^ ((v >> shift) & 255)) * 16777619) & 0xffffffff
    return h


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, text=True, capture_output=True, **kw)


def load_fixture():
    spec = importlib.util.spec_from_file_location('route_fixture', HERE / 'fixture.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--ares-smoke', action='store_true', help='compile an 8-tile Ares-only control flow smoke')
    ap.add_argument('--ares-full-smoke', action='store_true', help='compile all 1200 tiles for an Ares-only functional run')
    args = ap.parse_args()
    if args.ares_smoke and args.ares_full_smoke:
        raise SystemExit('choose one Ares smoke mode')
    out = args.output.resolve()
    if not out.is_relative_to(PRIVATE) or out == PRIVATE or out.exists():
        raise SystemExit('build path must be new and below ' + str(PRIVATE))
    out.mkdir(parents=True, exist_ok=False)
    fixture = load_fixture()
    manifest = fixture.make_manifest()
    fixture.validate(manifest)
    payload = bytearray()
    input_hashes = []
    out_hashes = []
    for rec in manifest['tiles']:
        data = fixture.payload(rec['route'], rec['tile'])
        if len(payload) != rec['offset'] - fixture.START:
            raise SystemExit('fixture payload address discontinuity')
        payload.extend(data)
        input_hashes.append(fnv(data))
        out_hashes.append(fnv(fixture.oracle(data)))
    payload_path = out / 'tile_payload.bin'
    payload_path.write_bytes(payload)
    manifest['payload_sha256'] = sha(payload)
    manifest['build_domain'] = 'HOST'
    (out / 'fixture_manifest.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')

    guest = out / 'guest'
    guest.mkdir()
    for name in ('Makefile', 'guest.c', 'route_locality.h'):
        shutil.copy2(HERE / name, guest / name)
    for name in ('t64_stack_entry.S',):
        shutil.copy2(ROOT / 'benchmarks/n64/rdram_ras_probe' / name, guest / name)
    for name in ('crash_recovery.c', 'crash_recovery.h', 'hardware_telemetry.h', 'sc64aux.c', 'sc64aux.h'):
        shutil.copy2(ROOT / 'benchmarks/n64' / name, guest / name)
    shutil.copy2(QI / 'rsp_multipos_q6.S', guest / 'rsp_multipos_q6.S')
    shutil.copytree(QI, out / 'q6_integrated_probe', ignore=shutil.ignore_patterns('obj', '*.z64', '*.elf'))
    exp = '/* Generated from the independent Python fixture and scalar oracle. */\n'
    exp += 'static const uint32_t rlp_expected_input_fnv[1200] = {\n'
    exp += ',\n'.join('0x%08xu' % h for h in input_hashes) + '\n};\n'
    exp += 'static const uint32_t rlp_expected_fnv[1200] = {\n'
    exp += ',\n'.join('0x%08xu' % h for h in out_hashes) + '\n};\n'
    (guest / 'obj').mkdir()
    (guest / 'obj/route_expected.h').write_text(exp)
    source_pins = {}
    for p in sorted([*HERE.glob('*.py'), *HERE.glob('*.c'), *HERE.glob('*.h'), HERE / 'Makefile']):
        source_pins[p.relative_to(ROOT).as_posix()] = sha(p.read_bytes())
    for p in (QI / n for n in ('main.c', 'contract.h', 'q6_contract.h', 'rsp_multipos_q6.S', 'oracle.json', 'oracle_generated.h', 'build_id.h')):
        source_pins[p.relative_to(ROOT).as_posix()] = sha(p.read_bytes())
    for p in (ROOT / 'benchmarks/n64' / n for n in ('crash_recovery.c', 'crash_recovery.h', 'hardware_telemetry.h', 'sc64aux.c', 'sc64aux.h', 'rdram_ras_probe/t64_stack_entry.S')):
        source_pins[p.relative_to(ROOT).as_posix()] = sha(p.read_bytes())
    build_mode = ('ares_smoke_8_tiles' if args.ares_smoke else
                  'ares_full_smoke_1200_tiles' if args.ares_full_smoke else
                  'physical_full_1200_tiles')
    build_id = sha(json.dumps({'source_pins': source_pins, 'build_mode': build_mode}, sort_keys=True).encode())
    (guest / 'obj/route_expected.h').write_text(exp + '#define RLP_BUILD_ID "' + build_id + '"\n')
    make_cmd = ['make', '-C', str(guest), 'all']
    if args.ares_smoke or args.ares_full_smoke:
        make_cmd.append('RLP_EMU_SMOKE=1')
    if args.ares_full_smoke:
        make_cmd.append('RLP_EMU_FULL_FOOTPRINT=1')
    cp = subprocess.run(make_cmd, text=True, capture_output=True)
    (out / 'build.log').write_text(cp.stdout + cp.stderr)
    if cp.returncode:
        raise SystemExit('MIPS build failed; see ' + str(out / 'build.log'))
    elf = guest / 'obj/route_locality_base.elf'
    symbols = run([str(TOOL / 'bin/mips64-elf-nm'), '-n', str(elf)]).stdout
    (out / 'linked_symbols.txt').write_text(symbols)
    sym = {line.split()[-1]: int(line.split()[0], 16) for line in symbols.splitlines() if len(line.split()) == 3}
    if sym.get('t64_stack_entry') != 0x80000400 or sym.get('end', 0xffffffff) >= 0x80300000:
        raise SystemExit('code/static-data layout reaches fixture ROM window or stack entry is unexpected')
    base = (guest / 'route_locality_base.z64').read_bytes()
    if len(base) > fixture.START:
        raise SystemExit('base ROM overlaps tile fixture')
    rom = bytearray(fixture.ROM_BYTES)
    rom[:len(base)] = base
    rom[fixture.START:fixture.START + len(payload)] = payload
    rom[0x3b:0x3e] = b'NZL'
    rom_path = out / 'route_locality.z64'
    rom_path.write_bytes(rom)

    expected = {}
    for mode in range(4):
        trace_name = 'divergent' if mode & 2 else 'clustered'
        if args.ares_smoke:
            trace = ([[r, t] for r in range(4) for t in range(2)] if trace_name == 'clustered'
                     else [[r, t] for t in range(2) for r in range(4)])
        else:
            trace = manifest['traces'][trace_name]
        route_hash = 2166136261
        output_hash = 2166136261
        for route, tile in trace:
            route_hash = mix(mix(route_hash, route), tile)
            output_hash = ((output_hash ^ out_hashes[route * fixture.TILES_PER_EXPERT + tile]) * 16777619) & 0xffffffff
        expected[str(mode)] = {'trace_hash': '%08x' % route_hash, 'output_hash': '%08x' % output_hash,
                               'input_hash': '%08x' % fnv(b''.join(fixture.payload(r, t) for r, t in trace)),
                               'tiles': len(trace), 'bytes': len(trace) * fixture.TILE_BYTES,
                               'trace': trace_name, 'overlap': bool(mode & 1)}
    pins = {str(TOOL / n): sha((TOOL / n).read_bytes()) for n in
            ('bin/mips64-elf-gcc', 'bin/mips64-elf-as', 'include/n64.mk', 'mips64-elf/lib/libdragon.a', 'mips64-elf/lib/n64.ld')}
    result = {'schema': 'tensor64-route-locality-build-v1', 'domain': 'HOST', 'data_status': 'UNCLEAN',
              'source_commit': run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD']).stdout.strip(),
              'source_pins': source_pins, 'build_mode': build_mode, 'build_id': build_id, 'toolchain_sha256': pins,
              'fixture_manifest_sha256': sha((out / 'fixture_manifest.json').read_bytes()),
              'payload_sha256': sha(payload), 'rom_sha256': sha(rom), 'rom_bytes': len(rom),
              'tile_payload_offset': fixture.START, 'tile_payload_bytes': len(payload), 'capture_bytes': 520 + 4 * 864,
              'capture_mutable_interval': list(fixture.MUTABLE), 'static_end': sym['end'],
              'expected': expected, 'physical_run_performed': False,
              'limitations': ['Prescribed access order; it is not a learned or live router decision.',
                              'Independent tiles are a synthetic memory-order probe, not causal language-model execution.',
                              'ROM build and emulator behavior do not establish physical timing or correctness.',
                              'The 8-tile Ares smoke does not cover the full footprint; the 1200-tile Ares run validates emulator control flow only.']}
    (out / 'manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: result[k] for k in ('build_id', 'rom_sha256', 'rom_bytes', 'tile_payload_bytes', 'static_end', 'expected')}, indent=2))


if __name__ == '__main__':
    main()
