#!/usr/bin/env python3
"""Run the G3 builder with an optional lever10 guest shadow probe."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import runpy
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUILDER = ROOT / 'scripts/build_g3_stream_decoder_v1.py'
FLAG = '--g3-l10-guest-shadow'
sys.path.insert(0, str(ROOT))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    args = sys.argv[1:]
    if args.count(FLAG) > 1:
        raise SystemExit('duplicate ' + FLAG)
    enabled = FLAG in args
    args = [x for x in args if x != FLAG]
    if args.count('--output-root') != 1:
        raise SystemExit('exactly one --output-root required')
    index = args.index('--output-root')
    if index + 1 >= len(args) or args[index + 1].startswith('--'):
        raise SystemExit('missing output root')
    out = Path(args[index + 1]).resolve()
    if not out.is_relative_to(HERE) or out == HERE:
        raise SystemExit('output root must be inside lever10/')
    if enabled and not {'--g3-sustained', '--g3-physical', '--g3-t75'}.issubset(args):
        raise SystemExit('guest probe requires the sustained physical-layout T75 build')
    from codesign.binding_chain_750.lever10 import stage_guest
    original_run, original_argv = subprocess.run, sys.argv
    count = 0
    compiled_hashes = {}
    compiled_rom_build_id = None

    def run(argv, *pos, **kw):
        nonlocal count, compiled_hashes, compiled_rom_build_id
        if enabled and isinstance(argv, list) and argv and Path(str(argv[0])).name == 'make':
            if count:
                raise RuntimeError('multiple make invocations: refusing ambiguous staging')
            project_args = [str(a).split('=', 1)[1] for a in argv if str(a).startswith('PROJECT_ROOT=')]
            if len(project_args) != 1:
                raise RuntimeError('unexpected make PROJECT_ROOT')
            source = Path(project_args[0]).resolve()
            if not source.is_relative_to(out) or source.name != 'source':
                raise RuntimeError('unexpected source staging root')
            cdir = source / 'benchmarks/n64/e2e_decoder_v1'
            id_indices = [i for i, a in enumerate(argv) if str(a).startswith('ROM_BUILD_ID=')]
            if len(id_indices) != 1:
                raise RuntimeError('unexpected make ROM_BUILD_ID')
            stage_guest.stage(cdir)
            compiled_hashes = {n: sha(cdir / n) for n in ('main.c', 'e2e_core.c', 'Makefile', 'rsp_l10_guest.S', 'guest_probe.c', 'guest_probe.h')}
            digest = hashlib.sha256(json.dumps(compiled_hashes, sort_keys=True).encode()).hexdigest()[:12]
            argv = list(argv)
            index = id_indices[0]
            compiled_rom_build_id = str(argv[index]).split('=', 1)[1] + ':l10-' + digest
            argv[index] = 'ROM_BUILD_ID=' + compiled_rom_build_id
            count += 1
        return original_run(argv, *pos, **kw)

    try:
        if enabled:
            subprocess.run = run
        sys.argv = [str(BUILDER), *args]
        runpy.run_path(str(BUILDER), run_name='__main__')
    finally:
        subprocess.run = original_run
        sys.argv = original_argv
    if enabled and count != 1:
        raise SystemExit(f'guest staging failed closed: make count={count}')
    target = out / 'g5l2'
    result = {'enabled': enabled, 'staging_count': count,
              'rom_sha256': sha(target / 'x5v6_g5l2.z64'),
              'elf_sha256': sha(target / 'x5v6_g5l2.elf'),
              'builder_sha256': sha(BUILDER), 'compiled_source_sha256': compiled_hashes,
              'compiled_rom_build_id': compiled_rom_build_id,
              'note': 'upstream manifest build ID and source hashes are calculated before staging; the enabled ROM ID has an l10 suffix; use this receipt for final values',
              'physical_console': 'NOT RUN', 'emulator': 'NOT RUN'}
    (out / 'lever10-build.json').write_text(json.dumps(result, indent=2, sort_keys=True) + '\n')
    print('lever10 build:', json.dumps({k: result[k] for k in ('enabled', 'staging_count', 'rom_sha256')}))

if __name__ == '__main__':
    main()
