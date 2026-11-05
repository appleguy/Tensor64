#!/usr/bin/env python3
"""Research bridge builder; reuses the local pinned Ares profiler libraries.

Only writes to --outdir. Does not rebuild or change the shared Ares checkout.
"""
import argparse
import hashlib
import json
import platform
import shlex
import subprocess
from pathlib import Path


def build(root, out):
    root, out = Path(root).resolve(), Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    ninja = (root / 'build_t64/build.ninja').read_text()
    lines = ninja.splitlines()
    def block(prefix):
        start = next(i for i, s in enumerate(lines) if s.startswith(prefix))
        result = {}
        for s in lines[start+1:]:
            if not s.startswith('  '): break
            k, _, v = s.strip().partition(' = ')
            result[k] = v
        return result
    obj = block('build ares/CMakeFiles/ares.dir/n64/rsp/rsp.cpp.o:')
    link = block('build desktop-ui/ares.app/Contents/MacOS/ares:')
    cmd = ['clang++', '-std=c++20', '-O3', '-mcpu=native', '-fwrapv',
           '-fno-strict-aliasing', '-fno-char8_t', '-Wno-parentheses',
           '-Wno-deprecated-declarations', '-dynamiclib', '-Wl,-dead_strip']
    cmd += shlex.split(obj['DEFINES']) + shlex.split(obj['INCLUDES'])
    cmd += [str(Path(__file__).with_name('ares_bridge.cpp')),
            'nall/nall/CMakeFiles/nall.dir/nall.cpp.o',
            'nall/nall/CMakeFiles/nall.dir/sljitAllocator.cpp.o']
    # Match the existing ABI and resolve its original dependency graph.
    cmd += shlex.split(link['LINK_LIBRARIES']) + shlex.split(link['LINK_PATH'])
    cmd += ['-Wl,-rpath,' + str(root / '.deps/ares-deps-macos-universal/lib'),
            '-o', str(out / 'ares_equiv.dylib')]
    run = subprocess.run(cmd, cwd=root / 'build_t64', capture_output=True, text=True)
    (out / 'build.stdout').write_text(run.stdout)
    (out / 'build.stderr').write_text(run.stderr)
    if run.returncode:
        raise RuntimeError(f'clang++ exit {run.returncode}; see {out / "build.stderr"}')
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    revision = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'],
                              check=True, capture_output=True, text=True).stdout.strip()
    receipt = {'schema': 'rsp-equiv-ares-build/v1', 'revision': revision,
               'host': platform.platform(), 'machine': platform.machine(),
               'cpu': subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip(),
               'argv': cmd, 'ares_archive_sha256': sha(root / 'build_t64/ares/libares.a'),
               'bridge_sha256': sha(out / 'ares_equiv.dylib'),
               'rsp_source_sha256': sha(root / 'ares/n64/rsp/rsp.cpp'),
               'vpu_source_sha256': sha(root / 'ares/n64/rsp/interpreter-vpu.cpp')}
    (out / 'ares-build.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps({'result': 'built', 'cpu': receipt['cpu'], 'path': str(out / 'ares_equiv.dylib')}))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--ares-root', default='/Volumes/NVM/AI_Coding_Projects/third-party/ares')
    ap.add_argument('--outdir', required=True)
    args = ap.parse_args()
    build(args.ares_root, args.outdir)
