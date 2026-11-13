#!/usr/bin/env python3
"""Inject experimental chain telemetry through the existing staged builder.

NOT capture-ready: sparse clock certification, capacity and physical invariants
remain unresolved. This entry point makes no readiness claim.
"""
import hashlib
import json
import runpy
import secrets
import re
import sys
from pathlib import Path
import stage_hooks
import stage_runtime

HERE = Path(__file__).resolve().parent
LEVER = HERE.parent
TOOL_FILES = {'n64tool_sha256': 'bin/n64tool', 'mips64_elf_gcc_sha256': 'bin/mips64-elf-gcc',
              'libdragon_archive_sha256': 'mips64-elf/lib/libdragon.a', 'n64_mk_sha256': 'include/n64.mk'}


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def identity_hash(inputs):
    return hashlib.sha256(json.dumps(inputs, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def toolchain_pin(args):
    prefix = '/Users/tech/.local/share/n64-toolchain'
    options = [i for i, v in enumerate(args) if v == '--n64-inst' or v.startswith('--n64-inst=')]
    if len(options) > 1:
        raise ValueError('duplicate n64 toolchain')
    if options:
        i = options[0]
        prefix = args[i].split('=', 1)[1] if '=' in args[i] else args[i + 1]
    return {'prefix': prefix, **{key: digest(Path(prefix) / rel) for key, rel in TOOL_FILES.items()}}


def main():
    args = sys.argv[1:]
    if args.count('--telemetry-heartbeat') > 1:
        raise SystemExit('duplicate heartbeat option')
    heartbeat = '--telemetry-heartbeat' in args
    if heartbeat:
        args.remove('--telemetry-heartbeat')
    nonce_args = [a for a in args if a.startswith('--telemetry-nonce=')]
    if len(nonce_args) > 1:
        raise SystemExit('duplicate telemetry nonce')
    nonce = nonce_args[0].split('=', 1)[1] if nonce_args else secrets.token_hex(32)
    if not re.fullmatch(r'[0-9a-f]{64}', nonce):
        raise SystemExit('telemetry nonce must be 64 lowercase hex digits')
    if nonce_args:
        args.remove(nonce_args[0])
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
    identity_inputs = None
    toolchain = toolchain_pin(args)

    def write(p, data):
        nonlocal count, build_id, identity_inputs
        if (p.name == 'main.c' and p.parent.name == 'e2e_decoder_v1'
                and out in p.parents and 'source' in p.parts
                and b'static void g3_shared_retire(void *ctx)' in data):
            if count:
                raise ValueError('duplicate runtime staging')
            chain = p.with_name('x5v6_chain.h')
            # This preimage is non-circular. A recorded nonce makes distinct
            # invocations distinguishable even if a later build stage changes;
            # supplying the same nonce makes this part reproducible.
            src = out / 'g5l2/source'
            fsroot = out / 'g5l2/build/obj/fsroot'
            inventory = lambda root: {str(q.relative_to(root)): digest(q)
                                      for q in sorted(root.rglob('*')) if q.is_file()}
            identity_inputs = {'schema': 'lever9-telemetry-identity-v2', 'nonce': nonce,
                               'arm': 'B' if split else 'A', 'mode': mode,
                               'args': identity_args, 'selected_main_sha256': hashlib.sha256(data).hexdigest(),
                               'source_before_injection': inventory(src), 'rom_assets': inventory(fsroot),
                               'toolchain': toolchain,
                               'instrumentation': {name: hashlib.sha256(content).hexdigest() for name, content in inputs.items()},
                               'builder_sha256': digest(HERE / 'build_experimental.py'),
                               'whole_run_heartbeat': heartbeat}
            build_id = identity_hash(identity_inputs)
            new_main = stage_runtime.transform_main(data.decode(), split, mode, build_id, heartbeat=heartbeat).encode()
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
    if manifest['toolchain'] != toolchain:
        raise SystemExit('toolchain changed during build')
    receipt = {'experimental': True, 'capture_ready': False, 'build_id': build_id,
               'arm': 'B' if split else 'A', 'mode': mode, 'whole_run_heartbeat': heartbeat,
               'identity_inputs': identity_inputs,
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
