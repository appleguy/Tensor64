#!/usr/bin/env python3
"""Run the pinned G3 pilot once; never retry a failed hardware trial."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
PRIVATE = Path('/Volumes/NVM/Tensor64-Private/working/g3_synth_champion_v1/runtime_binding')
REFERENCE = PRIVATE / 't75_pass28c_default_run_v1'
BUILD = PRIVATE / 't75_pass28c_default_v1/g5l2'
BANK = PRIVATE / 'sol11_synthetic_trained_geometry_v1.bin'
VERIFY = PRIVATE / 'sd_verify_ffna_trainedgeom_v1/sd_file_verify.z64'
EXPECTED = PRIVATE / 't75_frozen_physical_v2/replay.log'
OUTPUT = Path('/Volumes/NVM/Tensor64-Private/working/sabi-sc64-runs')
INBOX = Path('/Volumes/NVM/Paperclip/workspaces/platform-lead-outside/lanes/t64-hw-sonnet/INBOX.md')
PINS = {
    'rom_sha256': '3ceabcfba7370b635c4b6bb438931f76129ce6db16fb37bcef1cf98a8a25447c',
    'elf_sha256': '2dcc96e7c9192ac4aa65e6841670ba07f7ddca531f36cc150a33a6a75cc26841',
    'verify_rom_sha256': '59b72281c7b5184390413bcbf2f3e04d53cd3f2b2c8a7eb0c519a47c59660740',
    'bank_sha256': 'eec4461d0aec979620e6cfa4a7cf65fbfc768ba791dbf90b6495dd967ae44f5e',
    'expected_sha256': '7c62667256026cbb663b3ea1f6e90ebda78fc140336dbd103f1a6f5e35b47ad5',
}


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def escalate(result):
    # Lock the inbox itself and archive its previous text before appending.
    with INBOX.open('a+') as inbox:
        fcntl.flock(inbox, fcntl.LOCK_EX)
        inbox.seek(0)
        old = inbox.read()
        with tempfile.NamedTemporaryFile(mode='w', prefix='INBOX.before-sabi-', dir=INBOX.parent, delete=False) as backup:
            backup.write(old)
        inbox.seek(0, os.SEEK_END)
        inbox.write(f'\nc-sabi-sc64: blocked; see {result}\n')
        inbox.flush()
        os.fsync(inbox.fileno())


def run(build_only=False):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix='g3-', dir=OUTPUT))
    result = out / 'RESULT.txt'
    try:
        ref = json.loads((REFERENCE / 'inputs.json').read_text())
        if any(ref.get(k) != v for k, v in PINS.items()):
            raise ValueError('reference pin mismatch')
        for path, pin in ((VERIFY, 'verify_rom_sha256'), (BANK, 'bank_sha256'), (EXPECTED, 'expected_sha256')):
            if digest(path) != PINS[pin]:
                raise ValueError(f'{pin} mismatch')
        # Keep the original Terra build immutable, including its object files.
        build = out / 'build'
        shutil.copytree(BUILD, build, symlinks=True)
        meta = json.loads((build / 'manifest.json').read_text())
        cmd = list(meta['build_command'])
        cmd.insert(1, '-B')
        env = os.environ.copy()
        env['N64_INST'] = meta['toolchain']['prefix']
        toolchain = Path(env['N64_INST'])
        for rel, pin in (('include/n64.mk', 'n64_mk_sha256'), ('bin/mips64-elf-gcc', 'mips64_elf_gcc_sha256'), ('mips64-elf/lib/libdragon.a', 'libdragon_archive_sha256')):
            if digest(toolchain / rel) != meta['toolchain'][pin]:
                raise ValueError(f'toolchain mismatch: {rel}')
        env['PATH'] = str(Path(env['N64_INST']) / 'bin') + os.pathsep + env.get('PATH', '')
        with (out / 'build.log').open('w') as log:
            subprocess.run(cmd, cwd=build / 'build', env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1800)
        rom, elf = build / 'build/e2e_decoder_v1.z64', build / 'build/obj/e2e_decoder_v1.elf'
        subprocess.run([sys.executable, str(ROOT / 'benchmarks/n64/patch_telemetry_rom_header.py'), str(rom)], check=True, stdout=subprocess.DEVNULL)
        with rom.open('r+b') as f:
            f.write(bytes.fromhex('801f0705'))
        if digest(rom) != PINS['rom_sha256'] or digest(elf) != PINS['elf_sha256']:
            raise ValueError('rebuilt ROM/ELF differs from pinned reference')
        shutil.copyfile(rom, build / meta['rom_file'])
        shutil.copyfile(elf, build / meta['elf_file'])
        if build_only:
            result.write_text('PASS: rebuilt ROM and ELF match pinned reference; no console operation\n')
            print(result.read_text().strip())
            print(f'Result: {result}')
            return 0
        trial = out / 'trial'
        cmd = [sys.executable, str(ROOT / 'benchmarks/n64/g3_champ16k_runtime_v1/run_sustained_physical.py'),
               '--build', str(build), '--verify-rom', str(VERIFY), '--bank', str(BANK), '--expected', str(EXPECTED),
               '--output', str(trial), '--bank-sha256', PINS['bank_sha256'], '--verify-timeout', '1200',
               '--hold-timeout', '2400', '--wait-timeout', '3600', '--park-readback', str(out / 'park-readback.z64')]
        with (out / 'run.log').open('w') as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=6200)
        data = json.loads((trial / 'result.json').read_text())
        rows = data['tokens']
        if not data.get('passed') or len(rows) != 128 or data.get('runtime_guard') != 'T64BENCH,G3_MEMORY_GUARD,checks=255,heap=ok,stack=ok':
            raise ValueError('strict result or guard failed')
        ms = sum(int(r['total_ticks']) * 1000 / int(r['ticks_per_sec']) for r in rows) / len(rows)
        if abs(ms - 777.092261) > 0.05:
            raise ValueError(f'timing outside tolerance: {ms:.6f} ms/token')
        result.write_text(f'PASS: 128/128 IDs and CRCs; guard 255/255; bank and park verified; {ms:.6f} ms/token\n')
    except Exception as exc:
        result.write_text(f'Blocked: {type(exc).__name__}: {exc}\n')
        if not build_only:
            try:
                escalate(result)
            except OSError as notify_error:
                print(f'Escalation failed: {notify_error}', file=sys.stderr)
        print(result.read_text().strip())
        print(f'Result: {result}')
        return 1
    print(result.read_text().strip())
    print(f'Result: {result}')
    return 0


if __name__ == '__main__':
    if sys.argv[1:] not in ([], ['--check-build']):
        sys.exit('usage: sc64_run_g3_pilot.py [--check-build]')
    sys.exit(run(build_only=bool(sys.argv[1:])))
