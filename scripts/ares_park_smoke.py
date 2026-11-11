#!/usr/bin/env python3
"""Boot park ROM on the local CPU-only Ares core and inspect its VI framebuffer."""
import argparse
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument('rom', type=Path)
    p.add_argument('--ares', type=Path, default=Path(os.environ.get('T64_DRYRUN_ARES_ROOT', '/Volumes/NVM/AI_Coding_Projects/third-party/ares')))
    args = p.parse_args()
    ares = args.ares.resolve()
    lines = (ares / 'build_t64/build.ninja').read_text().splitlines()

    def block(prefix):
        start = next(i for i, line in enumerate(lines) if line.startswith(prefix))
        result = {}
        for line in lines[start + 1:]:
            if not line.startswith('  '):
                break
            key, _, value = line.strip().partition(' = ')
            result[key] = value
        return result

    obj = block('build ares/CMakeFiles/ares.dir/n64/rsp/rsp.cpp.o:')
    link = block('build desktop-ui/ares.app/Contents/MacOS/ares:')
    with tempfile.TemporaryDirectory(prefix='t64-ares-park-') as tmp:
        executable = Path(tmp) / 'screen'
        cmd = ['clang++', '-std=c++20', '-O3', '-mcpu=native', '-DNDEBUG', '-fwrapv',
               '-fno-strict-aliasing', '-fno-char8_t', '-Wno-deprecated-declarations',
               '-Wno-parentheses', '-DMIA_LIBRARY', '-I' + str(ares),
               *shlex.split(obj['DEFINES']), *shlex.split(obj['INCLUDES']),
               str(ROOT / 'scripts/ares_park_smoke.cpp'),
               'nall/nall/CMakeFiles/nall.dir/nall.cpp.o',
               'nall/nall/CMakeFiles/nall.dir/sljitAllocator.cpp.o',
               *shlex.split(link['LINK_LIBRARIES']), *shlex.split(link['LINK_PATH']),
               '-Wl,-rpath,' + str(ares / '.deps/ares-deps-macos-universal/lib'),
               '-Wl,-dead_strip', '-o', str(executable)]
        subprocess.run(cmd, cwd=ares / 'build_t64', check=True)
        subprocess.run([str(executable), str(args.rom.resolve())], check=True, timeout=60)


if __name__ == '__main__':
    main()
