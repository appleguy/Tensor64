#!/usr/bin/env python3
"""Stage the default-off 3-prefix/4-tail/3-expert G3 release schedule."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
BUILDER = ROOT / 'scripts/build_g3_stream_decoder_v1.py'
FLAG = '--g3-ring-release'
sys.path.insert(0, str(ROOT))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main():
    on = FLAG in sys.argv[1:]
    if sys.argv[1:].count(FLAG) > 1:
        raise SystemExit('duplicate release-schedule flag')
    args = [a for a in sys.argv[1:] if a != FLAG]
    if args.count('--output-root') != 1:
        raise SystemExit('exactly one --output-root required')
    i = args.index('--output-root')
    if i + 1 == len(args):
        raise SystemExit('missing output root')
    out = Path(args[i + 1]).resolve()
    if not out.is_relative_to(HERE) or out == HERE:
        raise SystemExit('output root must be inside lever9/')
    if on and not {'--g3-sustained', '--g3-physical', '--g3-t75'}.issubset(args):
        raise SystemExit('release schedule requires guarded physical sustained T75')
    if on and any('two-slot' in a or 'split-ring' in a or 'ffn-data-pad' in a for a in args):
        raise SystemExit('incompatible ring/data-layout option')
    count = 0
    original_write = Path.write_bytes
    if on:
        from codesign.binding_chain_750.lever9 import stage_schedule

    def staged_write(p, data):
        nonlocal count
        if (on and p.name == 'main.c' and p.parent.name == 'e2e_decoder_v1'
                and out in p.parents and 'source' in p.parts
                and b'static void g3_shared_retire(void *ctx)' in data):
            if count:
                raise ValueError('release schedule main already patched')
            edits = {
                'x5v6_ring_sched.h': stage_schedule.patch_sched,
                'x5v6_chain.h': stage_schedule.patch_chain,
                'e2e_core.h': stage_schedule.patch_header,
                'e2e_core.c': stage_schedule.patch_core,
            }
            transformed = {name: fn(p.with_name(name).read_text()).encode()
                           for name, fn in edits.items()}
            data = stage_schedule.patch_main(data.decode()).encode()
            for name, content in transformed.items():
                original_write(p.with_name(name), content)
            count += 1
        return original_write(p, data)

    try:
        if on:
            Path.write_bytes = staged_write
        sys.argv = [str(BUILDER), *args]
        runpy.run_path(str(BUILDER), run_name='__main__')
    finally:
        Path.write_bytes = original_write
    if on and count != 1:
        raise SystemExit(f'staging failed closed: main count={count}')
    target = out / 'g5l2'
    manifest = target / 'manifest.json'
    metadata = json.loads(manifest.read_text())
    geometry = metadata['geometry']
    if on:
        from scripts import x5v6_moe
        records = x5v6_moe.validate_group(
            (target / 'build/obj/fsroot/x5v6_core_0.bin').read_bytes(), 10, 640)
        if {r['shared_bytes'] for r in records} != {883328} or {r['expert_bytes'] for r in records} != {495360}:
            raise ValueError('unrecognized trained bank geometry')
        if geometry['slots'] != 3 or geometry['slot_bytes'] != 1378688:
            raise ValueError('unrecognized baseline ring')
        geometry.update(slots=3, slot_bytes=198144, prefix_slots=3, tail_slots=4, expert_slots=3,
                        prefix_bytes=198144, tail_bytes=685184, expert_bytes=495360,
                        ring_bytes=4821248, ring_delta_bytes=685184,
                        slot_rule='QKV k%3 after final Q/K/V; tail k%4 after final W_D; expert k%3 after full final pass')
        metadata['g3_runtime'].update(ring_layout='prefix3-tail4-expert3',
                                     release_schedule=True, pi_phases_per_load=3,
                                     physical_fit='NOT RUN; projected memory plus linked delta required')
        metadata['rdram_estimated_bytes'] += geometry['ring_delta_bytes']
        manifest.write_text(json.dumps(metadata, indent=2, sort_keys=True) + '\n')
    source = target / 'source/benchmarks/n64/e2e_decoder_v1'
    names = ['main.c', 'x5v6_ring_sched.h', 'x5v6_chain.h', 'e2e_core.c', 'e2e_core.h']
    result = dict(enabled=on, staging_count=count, build_root=str(out),
                  build_script_sha256=sha(BUILDER),
                  compiled_source_sha256={name: sha(source/name) for name in names},
                  rom_sha256=sha(target/'x5v6_g5l2.z64'), geometry=geometry,
                  rdram_limit_bytes=metadata['rdram_limit_bytes'],
                  physical_console='NOT RUN')
    if on:
        result['stager_sha256'] = sha(stage_schedule.__file__)
    (out/'lever9-build.json').write_text(json.dumps(result, indent=2) + '\n')
    print('lever9 build:', json.dumps({k: result[k] for k in ('enabled', 'staging_count', 'rom_sha256')}))


if __name__ == '__main__':
    main()
