#!/usr/bin/env python3
"""Inject experimental chain telemetry through the existing staged builder.

NOT capture-ready: sparse clock certification, capacity and physical invariants
remain unresolved. This entry point makes no readiness claim.
"""
import hashlib
import json
import runpy
import sys
from pathlib import Path
import stage_hooks
import stage_runtime

HERE = Path(__file__).resolve().parent
LEVER = HERE.parent


def main():
    args = sys.argv[1:]
    opts = [a for a in args if a.startswith('--telemetry-mode=')]
    if len(opts) != 1 or opts[0].split('=', 1)[1] not in ('null', 'stamp'):
        raise SystemExit('require --telemetry-mode=null or --telemetry-mode=stamp')
    mode = opts[0].split('=', 1)[1]
    args.remove(opts[0])
    if args.count('--output-root') != 1:
        raise SystemExit('exactly one --output-root required')
    out = Path(args[args.index('--output-root') + 1]).resolve()
    if not out.is_relative_to(HERE) or out == HERE:
        raise SystemExit('output root must be beneath telemetry/')
    split = '--g3-ring-release' in args
    inputs = {name: (HERE / name).read_bytes() for name in
              (*stage_runtime.HEADERS, 'stage_runtime.py', 'stage_hooks.py')}
    identity_args = args[:]
    index = identity_args.index('--output-root')
    del identity_args[index:index + 2]
    old = Path.write_bytes
    count = 0
    build_id = None

    def write(p, data):
        nonlocal count, build_id
        if (p.name == 'main.c' and p.parent.name == 'e2e_decoder_v1'
                and out in p.parents and 'source' in p.parts
                and b'static void g3_shared_retire(void *ctx)' in data):
            if count:
                raise ValueError('duplicate runtime staging')
            chain = p.with_name('x5v6_chain.h')
            # build_optin has already applied its schedule edits before this write.
            # Non-circular identity: staged uninstrumented inputs + instrumentation
            # sources, arm and mode. Final source/ROM hashes bind it in the receipt.
            h = hashlib.sha256(b'lever9-telemetry-build-v1\0')
            for label, content in [('arm', b'B' if split else b'A'), ('mode', mode.encode()),
                                   ('args', json.dumps(identity_args, separators=(',', ':')).encode()),
                                   ('main.c', data)] + [
                (name, p.with_name(name).read_bytes()) for name in
                ('x5v6_chain.h', 'x5v6_ring_sched.h', 'e2e_core.c', 'e2e_core.h')
            ] + [(name, inputs[name]) for name in
                 (*stage_runtime.HEADERS, 'stage_runtime.py', 'stage_hooks.py')]:
                h.update(label.encode() + b'\0' + len(content).to_bytes(8, 'big') + content)
            build_id = h.hexdigest()
            new_main = stage_runtime.transform_main(data.decode(), split, mode, build_id).encode()
            new_chain = stage_hooks.transform(chain.read_text()).encode()
            for name in stage_runtime.HEADERS:
                dest = p.with_name(name)
                if dest.exists():
                    raise ValueError('staged telemetry header already exists: ' + name)
            for name in stage_runtime.HEADERS:
                old(p.with_name(name), inputs[name])
            old(chain, new_chain)
            data = new_main
            count += 1
        return old(p, data)

    try:
        Path.write_bytes = write
        sys.argv = [str(LEVER / 'build_optin.py'), *args]
        runpy.run_path(str(LEVER / 'build_optin.py'), run_name='__main__')
    finally:
        Path.write_bytes = old
    if count != 1:
        raise SystemExit(f'telemetry staging failed closed: count={count}')
    source = out / 'g5l2/source/benchmarks/n64/e2e_decoder_v1'
    def sha(path):
        return hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = json.loads((out / 'g5l2/manifest.json').read_text())
    receipt = {'experimental': True, 'capture_ready': False, 'build_id': build_id,
               'arm': 'B' if split else 'A', 'mode': mode,
               'rom_sha256': sha(out / 'g5l2/x5v6_g5l2.z64'),
               'manifest_sha256': sha(out / 'g5l2/manifest.json'),
               'build_inputs_sha256': manifest['build_inputs_sha256'],
               'header_sha256': {n: sha(source / n) for n in stage_runtime.HEADERS},
               'stager_sha256': {n: hashlib.sha256(inputs[n]).hexdigest() for n in
                                  ('stage_runtime.py', 'stage_hooks.py')},
               'toolchain': manifest['toolchain'],
               'build_command': manifest['build_command']}
    (out / 'telemetry-build.json').write_text(json.dumps(receipt, indent=2) + '\n')

if __name__ == '__main__':
    main()
