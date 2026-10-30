#!/usr/bin/env python3
"""HOST build, package, and private receipt for the Q6 decoded-reuse ROM."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import shutil
import subprocess
from datetime import datetime, timezone

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
TOOL = Path('/Volumes/NVM/AI_Agent_Runtime/tools/n64-toolchain')
DEFAULT_OUTPUT = Path('/Volumes/Vault/Agentic/Tensor64/working/q6_decoded_reuse')
SOURCES = (
    'benchmarks/n64/q6_integrated_probe/main_decoded_reuse.c',
    'benchmarks/n64/q6_integrated_probe/contract.h',
    'benchmarks/n64/q6_integrated_probe/q6_contract.h',
    'benchmarks/n64/q6_integrated_probe/rsp_multipos_q6.S',
    'benchmarks/n64/q6_integrated_probe/rsp_multipos_q6_reuse.S',
    'benchmarks/n64/q6_integrated_probe/oracle.json',
    'benchmarks/n64/q6_integrated_probe/generate_inputs.c',
    'benchmarks/n64/q6_integrated_probe/q6_expected_output_hashes.json',
    'benchmarks/n64/q6_integrated_probe/upstream_pins.json',
    'benchmarks/n64/q6_integrated_probe/preregistration.json',
    'benchmarks/n64/q6_integrated_probe/preregistration.sha256',
    'benchmarks/n64/q6_integrated_probe/verify_capture.py',
    'benchmarks/n64/q6_integrated_probe/verify_decoded_reuse_capture.py',
    'benchmarks/n64/q6_integrated_probe/state_comparator.py',
    'benchmarks/n64/q6_integrated_probe/test_probe.py',
    'benchmarks/n64/q6_integrated_probe/test_decoded_reuse.py',
    'benchmarks/n64/q6_integrated_probe/estimate_decoded_reuse.py',
    'benchmarks/n64/q6_integrated_probe/test_physical_runner.py',
    'benchmarks/n64/q6_integrated_probe/dry_run.py',
    'benchmarks/n64/q6_integrated_probe/CONSOLE_RECIPE.md',
    'benchmarks/n64/q6_integrated_probe/DECODED_REUSE_DESIGN.md',
    'benchmarks/n64/q6_integrated_probe/DECODED_REUSE_CONSOLE_RECIPE.md',
    'benchmarks/n64/q6_integrated_probe/Makefile.decoded_reuse',
    'benchmarks/n64/q6_integrated_probe/build_decoded_reuse.py',
    'benchmarks/n64/q6_integrated_probe/decoded_reuse_preregistration.json',
    'benchmarks/n64/q6_integrated_probe/decoded_reuse_preregistration.sha256',
    'benchmarks/n64/q6_integrated_probe/run_receipt.template.json',
    'scripts/run_rdram_probe_physical.py',
)
DEPENDENCIES = (
    'benchmarks/n64/rdram_ras_probe/t64_stack_entry.S',
    'benchmarks/n64/crash_recovery.c',
    'benchmarks/n64/crash_recovery.h',
    'benchmarks/n64/sc64aux.c',
    'benchmarks/n64/sc64aux.h',
    'scripts/sc64_live.py',
    'scripts/sc64_lock.py',
    'scripts/sc64_aux_control.py',
    'scripts/check_upstream_main_only.sh',
)
ARTIFACTS = (
    'q6_integrated.z64',
    'q6_integrated_base.z64',
    'obj/q6_integrated_base.elf',
    'obj/q6_integrated_base.map',
    'obj/rsp_multipos_q6.elf',
    'obj/rsp_multipos_q6.o',
    'obj/rsp_multipos_q6_reuse.elf',
    'obj/rsp_multipos_q6_reuse.o',
    'obj/weights.bin',
)
TOOL_FILES = (
    'include/n64.mk', 'mips64-elf/lib/libdragon.a', 'mips64-elf/lib/libdragonsys.a',
    'mips64-elf/lib/n64.ld', 'bin/mips64-elf-gcc', 'bin/mips64-elf-as',
    'bin/mips64-elf-ld', 'bin/mips64-elf-objcopy', 'bin/mips64-elf-nm', 'bin/mips64-elf-objdump',
    'bin/n64tool', 'bin/n64elfcompress', 'bin/n64sym',
)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def source_inventory() -> dict[str, str]:
    return {name: sha((ROOT / name).read_bytes()) for name in SOURCES + DEPENDENCIES}


def build_id() -> str:
    raw = json.dumps(source_inventory(), sort_keys=True, separators=(',', ':')).encode()
    return sha(raw)


def git(*args: str) -> str:
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


def package(base: Path, weights: Path, output: Path) -> None:
    data = bytearray(base.read_bytes())
    if len(data) > 0x100000:
        raise ValueError('linked ROM overlaps the weight bank')
    bank = weights.read_bytes()
    if len(bank) != 16 * 8192:
        raise ValueError('weight bank must hold 16 8-KiB fixtures')
    data.extend(bytes(0x400000 - len(data)))
    data[0x100000:0x120000] = bank
    data[0x3b:0x3e] = b'NZL'
    if data[:4] != bytes.fromhex('80371240'):
        raise ValueError('not a big-endian N64 ROM')
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(data)


def build(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    log = output / 'build.log'
    # A relative obj path avoids libdragon binary-symbol mismatches when the
    # immutable parent version directory contains hyphens. Do not patch SDK.
    command = ['make', '-C', str(output), '-f', str(HERE / 'Makefile.decoded_reuse'),
               'BUILD_DIR=obj', 'all']
    result = subprocess.run(command, cwd=output, text=True, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, check=False)
    log.write_text(result.stdout, encoding='utf-8')
    if result.returncode:
        raise RuntimeError(f'HOST build failed ({result.returncode}); see {log}')


def section_size(path: Path, section: str) -> int:
    output = subprocess.check_output([str(TOOL / 'bin/mips64-elf-objdump'), '-h', str(path)], text=True)
    for line in output.splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[1] == section:
            return int(fields[2], 16)
    raise ValueError(f'{section} section absent from {path}')


def receipt(output: Path) -> dict:
    source = source_inventory()
    dirty = subprocess.check_output(
        ['git', '-C', str(ROOT), 'status', '--porcelain', '--untracked-files=all', '--', *SOURCES, *DEPENDENCIES],
        text=True,
    ).strip()
    if dirty:
        raise RuntimeError('candidate source inventory must be committed and clean before receipt generation')
    source_commit = git('rev-parse', 'HEAD')
    prereg_path = ROOT / 'benchmarks/n64/q6_integrated_probe/decoded_reuse_preregistration.json'
    prereg_sha = sha(prereg_path.read_bytes())
    pin = (prereg_path.with_suffix('.sha256')).read_text().split()[0]
    if prereg_sha != pin:
        raise ValueError('candidate preregistration digest file differs')
    prereg = json.loads(prereg_path.read_text(encoding='utf-8'))
    artifacts = {name: {'sha256': sha((output / name).read_bytes()),
                        'bytes': (output / name).stat().st_size}
                 for name in ARTIFACTS}
    nm_output = subprocess.check_output(
        [str(TOOL / 'bin/mips64-elf-nm'), '-n', str(output / 'obj/q6_integrated_base.elf')], text=True)
    symbols = {line.split()[-1]: int(line.split()[0], 16) for line in nm_output.splitlines()
               if len(line.split()) == 3 and all(char in '0123456789abcdefABCDEF' for char in line.split()[0])}
    if symbols.get('t64_stack_entry') != 0x80000400:
        raise ValueError('guest entry point differs from the reserved stack entry')
    if symbols.get('end', symbols.get('_end', 0xffffffff)) >= 0x80100000:
        raise ValueError('guest BSS/heap headroom exceeds the frozen RDRAM layout')
    state_comparator = prereg['state_comparator']
    host_helpers = prereg['host_helpers_sha256']
    external_helpers = prereg['external_helpers']
    data = {
        'schema': 'tensor64.q6-decoded-reuse-build.v1',
        'domain': 'HOST',
        'data_status': 'UNCLEAN',
        'independent_review': False,
        'calibration_eligible': False,
        'built_at_utc': datetime.now(timezone.utc).isoformat(),
        'source_commit': source_commit,
        'source_commit_full': source_commit,
        'source_paths_clean': True,
        'shared_tree_dirty': bool(git('status', '--porcelain')),
        'build_id': sha(json.dumps(source, sort_keys=True, separators=(',', ':')).encode()),
        'source_sha256': source,
        'toolchain_sha256': {str(TOOL / name): sha((TOOL / name).read_bytes()) for name in TOOL_FILES},
        'compiler': subprocess.check_output([str(TOOL / 'bin/mips64-elf-gcc'), '--version'], text=True).splitlines()[0],
        'artifacts': artifacts,
        'symbols': {key: symbols[key] for key in (
            't64_stack_entry', 'capture', 'buffers', 'resident', 'groups', 'metadata', 'outputs', 'end'
        ) if key in symbols},
        'buffers_physical24': [
            (symbols['buffers'] & 0xffffff) + 2048,
            (symbols['buffers'] & 0xffffff) + 14336,
            symbols['resident'] & 0xffffff,
            symbols['groups'] & 0xffffff,
            symbols['metadata'] & 0xffffff,
            symbols['outputs'] & 0xffffff,
            symbols['capture'] & 0xffffff,
            0x180000,
        ],
        'rsp_text_bytes': {
            'baseline': section_size(output / 'obj/rsp_multipos_q6.elf', '.text'),
            'candidate': section_size(output / 'obj/rsp_multipos_q6_reuse.elf', '.text'),
        },
        'dmem': {
            'reservation_bytes': 4096,
            'candidate_extra_scratch_bytes': {'M2': 32, 'M4': 96, 'M8': 224},
            'candidate_active_scratch_bytes': {'M2': 32, 'M4': 96, 'M8': 0},
            'M8_mode': 'baseline A fallback; 224 B exceeds the 64 B available in the named layout gap',
        },
        'rom_regions': {'weight_offset': 0x100000, 'weight_bytes': 0x20000,
                        'capture_offset': 0x200000, 'capture_capacity': 0x100000},
        'preregistration_sha256': prereg_sha,
        'preregistration_path': str(output / 'decoded_reuse_preregistration.json'),
        'state_comparator_sha256': state_comparator['comparator_sha256'],
        'host_helpers_sha256': host_helpers,
        'external_helpers': external_helpers,
        'flags': '-march=vr4300 -mtune=vr4300 -mabi=o64 -O2 -fno-fast-math -ffp-contract=off; RSP: -march=mips1 -mabi=32',
        'candidate': {
            'schedule': 'R',
            'reuse_M': [2, 4],
            'fallback_M': [1, 8],
            'candidate_rsp_text_bytes': section_size(output / 'obj/rsp_multipos_q6_reuse.elf', '.text'),
            'baseline_rsp_text_bytes': section_size(output / 'obj/rsp_multipos_q6.elf', '.text'),
        },
        'residuals': [
            'No physical console run or hardware bit-exact check.',
            'Host schedule mirror does not execute assembled RSP instructions.',
            'Emulator evidence is separately reported and gives no hardware timing claim.',
            'Count tick estimate is ANALYTIC and uncalibrated; DMA service and dispatch are excluded.',
            'UNCLEAN: fixture-limited, no clean-data claim, no independent Tensor64 reviewer.',
        ],
    }
    # Materialize the portable offline preflight bundle without changing the shared probe build tree.
    shutil.copy2(ROOT / 'benchmarks/n64/q6_integrated_probe/dry_run.py', output / 'dry_run.py')
    shutil.copy2(ROOT / 'benchmarks/n64/q6_integrated_probe/DECODED_REUSE_CONSOLE_RECIPE.md', output / 'CONSOLE_RECIPE.md')
    for name in source:
        destination = output / 'source' / name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / name, destination)
    (output / 'decoded_reuse_preregistration.json').write_bytes(prereg_path.read_bytes())
    (output / 'decoded_reuse_preregistration.sha256').write_text(
        f'{prereg_sha}  decoded_reuse_preregistration.json\n', encoding='ascii')
    receipt_path = output / 'build_receipt.json'
    receipt_path.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n')
    rom_sha = artifacts['q6_integrated.z64']['sha256']
    runner = ROOT / 'scripts/run_rdram_probe_physical.py'
    capture = Path('/Volumes/NVM/Tensor64-Private/working/physical-sc64/q6-decoded-reuse/SCO-223-20261029')
    common = [
        'python3', str(runner), '--rom', str(output / 'q6_integrated.z64'),
        '--expect-sha', rom_sha, '--done-prefix', 'T64QI,DONE', '--output', str(capture),
        '--build-receipt', str(receipt_path), '--save-type', 'sram',
        '--console-identity', 'SC64A9NQ69', '--console-region', 'NTSC',
        '--expansion-pak-identity', '8 MiB RDRAM Expansion Pak',
        '--session-limit', '1200',
        '--purpose', 'SCO-223 Q6 decoded reuse matched pilot',
    ]
    (output / 'run_command.txt').write_text(
        'HOST / UNCLEAN. No console command was run by this task.\n\n'
        'Offline preflight command (safe; stops before live.guard and SC64 access):\n'
        + shlex.join(common + ['--offline-preflight']) + '\n\n'
        'Lead console command (future PHYS run; not executed by this task):\n'
        + shlex.join(common + ['--wait-lock', '300']) + '\n',
        encoding='utf-8',
    )
    return data


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation', required=True)
    identity_parser = sub.add_parser('identity')
    identity_parser.add_argument('--output', type=Path, required=True)
    build_parser = sub.add_parser('build')
    build_parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT)
    package_parser = sub.add_parser('package')
    package_parser.add_argument('--base', type=Path, required=True)
    package_parser.add_argument('--weights', type=Path, required=True)
    package_parser.add_argument('--output', type=Path, required=True)
    receipt_parser = sub.add_parser('receipt')
    receipt_parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.operation == 'identity':
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text('#define QI_BUILD_ID "' + build_id() + '"\n')
    elif args.operation == 'build':
        build(args.output.resolve())
    elif args.operation == 'package':
        package(args.base, args.weights, args.output)
    else:
        data = receipt(args.output.parent)
        print(json.dumps({'domain': 'HOST', 'rom_sha256': data['artifacts']['q6_integrated.z64']['sha256'],
                          'build_id': data['build_id'], 'source_commit': data['source_commit']}))


if __name__ == '__main__':
    main()
