#!/usr/bin/env python3
"""Build and run the headless software-RDP Ares harness; no console or GPU."""
import argparse
import hashlib
import os
from pathlib import Path
import shlex
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
ARES = Path('/Volumes/NVM/AI_Coding_Projects/third-party/ares')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--rom', type=Path, required=True)
    parser.add_argument('--log', type=Path, required=True)
    args = parser.parse_args()
    rom, log = args.rom.resolve(), args.log.resolve()
    lines = (ARES / 'build_t64/build.ninja').read_text().splitlines()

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
    with tempfile.TemporaryDirectory(prefix='t64-codec-ares-') as tmp:
        executable = Path(tmp) / 'guest'
        cmd = ['clang++', '-std=c++20', '-O3', '-mcpu=native', '-DNDEBUG', '-fwrapv',
               '-fno-strict-aliasing', '-fno-char8_t', '-Wno-deprecated-declarations',
               '-Wno-parentheses', '-DMIA_LIBRARY', '-I' + str(ARES),
               *shlex.split(obj['DEFINES']), *shlex.split(obj['INCLUDES']),
               str(HERE / 'guest_ares_cpu.cpp'), 'nall/nall/CMakeFiles/nall.dir/nall.cpp.o',
               'nall/nall/CMakeFiles/nall.dir/sljitAllocator.cpp.o',
               *shlex.split(link['LINK_LIBRARIES']), *shlex.split(link['LINK_PATH']),
               '-Wl,-rpath,' + str(ARES / '.deps/ares-deps-macos-universal/lib'),
               '-Wl,-dead_strip', '-o', str(executable)]
        subprocess.run(cmd, cwd=ARES / 'build_t64', check=True, timeout=120)
        env = os.environ.copy()
        env.pop('ARES_N64_GPU_RDP', None)
        with log.open('w') as out:
            out.write('ARES_HEADLESS_SOFTWARE_RDP emulator only\n')
            out.write('ROM_SHA256=' + hashlib.sha256(rom.read_bytes()).hexdigest() + '\n')
            out.flush()
            try:
                result = subprocess.run([str(executable), str(rom)], stdout=out,
                                        stderr=subprocess.STDOUT, timeout=250, env=env)
            except subprocess.TimeoutExpired:
                out.write('\nARES_RUN_TIMEOUT\n')
                raise
        content = log.read_text(errors='replace')
        if result.returncode or 'GPU_GUARD_PASS enable=0 implementation=null' not in content:
            raise RuntimeError(f'headless Ares failed with status {result.returncode}; see {log}')
        print(f'ARES_CPU_DONE log={log}')


if __name__ == '__main__':
    main()
