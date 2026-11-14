#!/usr/bin/env python3
"""Build the project headless Ares diagnostic; run one ROM with a hard timeout."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ARES = Path('/Volumes/NVM/AI_Coding_Projects/third-party/ares')

def main():
    if len(sys.argv) != 2:
        raise SystemExit('usage: run_guest_ares_cpu.py ROM')
    lines = (ARES / 'build_t64/build.ninja').read_text().splitlines()
    def block(prefix):
        start = next(i for i, line in enumerate(lines) if line.startswith(prefix))
        result = {}
        for line in lines[start + 1:]:
            if not line.startswith('  '): break
            key, _, value = line.strip().partition(' = ')
            result[key] = value
        return result
    obj = block('build ares/CMakeFiles/ares.dir/n64/rsp/rsp.cpp.o:')
    link = block('build desktop-ui/ares.app/Contents/MacOS/ares:')
    with tempfile.TemporaryDirectory(prefix='t64-l10-ares-') as tmp:
        executable = Path(tmp) / 'guest'
        cmd = ['clang++', '-std=c++20', '-O3', '-mcpu=native', '-DNDEBUG', '-fwrapv',
               '-fno-strict-aliasing', '-fno-char8_t', '-Wno-deprecated-declarations',
               '-Wno-parentheses', '-DMIA_LIBRARY', '-I' + str(ARES),
               *shlex.split(obj['DEFINES']), *shlex.split(obj['INCLUDES']),
               str(HERE / 'guest_ares_fixture.cpp'), 'nall/nall/CMakeFiles/nall.dir/nall.cpp.o',
               'nall/nall/CMakeFiles/nall.dir/sljitAllocator.cpp.o',
               *shlex.split(link['LINK_LIBRARIES']), *shlex.split(link['LINK_PATH']),
               '-Wl,-rpath,' + str(ARES / '.deps/ares-deps-macos-universal/lib'),
               '-Wl,-dead_strip', '-o', str(executable)]
        subprocess.run(cmd, cwd=ARES / 'build_t64', check=True, timeout=120)
        env = os.environ.copy()
        env.pop('ARES_N64_GPU_RDP', None)
        subprocess.run([str(executable), str(Path(sys.argv[1]).resolve())], check=True, timeout=200, env=env)

if __name__ == '__main__': main()
