#!/usr/bin/env bash
# CPU/EMULATOR ONLY. No network, SC64, console, training or GPU operations.
# Usage: scripts/demo_dryrun_sco292_v1.sh [--out NEW_DIRECTORY] [--corrupt-segment]
# Dependencies: B01/B07/B08, CPU PyTorch+numpy, libdragon, clang++, zhash,
# and the existing local ares build_t64 core archives (no GUI is launched).
# Override T64_DRYRUN_PYTHON, N64_INST or T64_DRYRUN_ARES_ROOT as needed.
# T64_DRYRUN_SOURCE_REVISION supplies provenance when running a Git archive.
# Python stays here because the fixture/export/layout APIs are PyTorch/Python.
# This checks transport and boot only: the ROM does not execute the CDB3 graph.
set -euo pipefail
ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
PYTHON=${T64_DRYRUN_PYTHON:-/Volumes/NVM/AI_Agent_Runtime/venvs/t64-training-cpu-20261027/bin/python}
export PYTHONDONTWRITEBYTECODE=1
exec "$PYTHON" - "$ROOT" "$@" <<'PY'
import argparse
import dataclasses
import json
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time

root = Path(sys.argv[1])
sys.path.insert(0, str(root))
parser = argparse.ArgumentParser(description='SCO-292 random 8K CDB3 byte pipeline; no hardware')
parser.add_argument('--out', type=Path)
parser.add_argument('--corrupt-segment', action='store_true', help='flip one mock-readback asset byte; must fail at stage 4')
args = parser.parse_args(sys.argv[2:])
base = Path('/Volumes/NVM/Tensor64-Private/working/sco292_demo_dryrun_v1')
base.mkdir(parents=True, exist_ok=True)
# A fresh directory makes stale success impossible, including after failure.
out = args.out.absolute() if args.out else base / ('run-' + os.urandom(4).hex())
out.mkdir(parents=True, exist_ok=False)
started = time.monotonic()
names = ['exporter', 'layout', 'rom_build', 'readback_verify', 'ares_headless_boot']
receipt = dict(schema='sco292-demo-dryrun-v1', data_status='UNCLEAN', evidence='HOST / EMULATOR',
    random_weights_only=True, physical_access=False, gpu_access=False, deployment_fit=False,
    trained_graph_executed=False, context_length=256, corrupt_segment=args.corrupt_segment,
    stages=[dict(stage=n, status='not_run', inputs=[], outputs=[]) for n in names],
    limitations=['Transport-only RDRAM reservations are not a full inference allocation.',
        'Random 8K weights with tiny prime Engram tables, not a trained checkpoint.',
        'Boot marker proves guest main reached; no CDB3 inference or hardware timing claim.'])

def save():
    receipt['wall_seconds'] = round(time.monotonic() - started, 3)
    temporary = out / 'receipt.partial.json'
    temporary.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n')
    temporary.replace(out / 'receipt.json')

def write(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    return path

def sha(path):
    result = subprocess.run(['zhash', str(path)], capture_output=True, text=True, check=True)
    match = re.match(r'^([0-9a-f]{64})\s', result.stdout)
    if not match:
        raise ValueError('invalid zhash output for ' + str(path))
    return match[1]

def pins(paths):
    return [dict(path=str(p), bytes=p.stat().st_size, sha256=sha(p)) for p in paths]

def command(argv, label, cwd=root, timeout=120):
    argv = [str(a) for a in argv]
    record = dict(argv=argv, cwd=str(cwd))
    with (out / (label + '.stdout')).open('w') as stdout, (out / (label + '.stderr')).open('w') as stderr:
        try:
            result = subprocess.run(argv, cwd=cwd, stdout=stdout, stderr=stderr, timeout=timeout)
            record['exit_code'] = result.returncode
        except subprocess.TimeoutExpired:
            record['exit_code'] = 124
        write(out / (label + '.command.json'), record)
    if record['exit_code']:
        raise RuntimeError(f'{label}: exit {record["exit_code"]}; see {out / (label + ".stderr")}')

def stage(index, inputs, work):
    current = receipt['stages'][index]
    current.update(status='running', inputs=pins(inputs))
    save()
    then = time.monotonic()
    try:
        outputs = work()
        current.update(status='pass', outputs=pins(outputs))
    except Exception as error:
        current.update(status='fail', error=str(error),
            outputs=pins(sorted(out.glob(names[index] + '.*'))))
        receipt['passed'] = False
        raise
    finally:
        current['wall_seconds'] = round(time.monotonic() - then, 3)
        save()

toolchain = Path(os.environ.get('N64_INST', str(Path.home() / '.local/share/n64-toolchain'))).resolve()
ares = Path(os.environ.get('T64_DRYRUN_ARES_ROOT', '/Volumes/NVM/AI_Coding_Projects/third-party/ares')).resolve()
exporter = root / 'scripts/export_cdb3_x5v6_v1.py'
emitter = root / 'scripts/emit_deployment_layout_v1.py'
verifier = root / 'scripts/rom_readback_verify_v1.py'
records = out / 'records'
layout_file = out / 'layout.json'
build = out / 'rom'
rom = out / 'demo.z64'
manifest_file = out / 'build_manifest.json'
mock = out / 'mock_readback.z64'

def export():
    import torch
    from scripts import export_cdb3_x5v6_v1 as ex
    from experiments.t64_quality.t64cs_hybrid import T64CSHybrid
    torch.set_num_threads(4)
    torch.manual_seed(1996)
    cfg = ex.cdb3_config(max_seq_len=256)
    model = T64CSHybrid(cfg).cpu().eval()
    with torch.no_grad():
        model.engram.v_proj.weight.normal_(0, 0.005)
    config = write(out / 'cdb3_config.json', dataclasses.asdict(cfg))
    # Metadata deliberately identifies untrained FP32 random state. No QAT parity claim.
    checkpoint = out / 'random_8k.pt'
    torch.save(dict(state_dict=model.state_dict(), fixture='random-8k-seed1996'), checkpoint)
    del model
    receipt['stages'][0]['inputs'] += pins([config, checkpoint])
    command([sys.executable, exporter, '--checkpoint', checkpoint, '--config', config,
             '--out', records], 'exporter')
    manifest = json.loads((records / 'manifest.json').read_text())
    receipt['residuals'] = manifest['residuals'] + ['never train on or score lockbox']
    for filename, entry in manifest['files'].items():
        path = records / filename
        if path.stat().st_size != entry['bytes'] or sha(path) != entry['sha256']:
            raise ValueError('exported file disagrees with manifest: ' + filename)
    return [records / 'manifest.json'] + [records / n for n in sorted(manifest['files'])]

def layout():
    from scripts import emit_deployment_layout_v1 as em
    manifest = json.loads((records / 'manifest.json').read_text())
    cfg = manifest['config']
    config = em.example_config()
    config['model'] = {k: cfg[k] for k in ('d_model', 'vocab_size', 'head_rank', 'n_groups',
        'n_physical_layers', 'loops', 'kv_share_loops', 'n_kv_heads', 'head_dim', 'max_seq_len')}
    config['model']['model_id'] = 'cdb3_random8k_transport_only'
    deployment = config['deployment']
    deployment.update(context_length=256, regions=[
        dict(id=n, size_bytes=s, buffer_count=1, basis='Transport-only boot harness; not inference fit')
        for n, s in [('stack', 131072), ('heap', 131072), ('pi_input', 262144)]],
        assets=[dict(id=Path(n).stem, size_bytes=entry['bytes'], destination_region='pi_input')
                for n, entry in sorted(manifest['files'].items())])
    config_file = write(out / 'deployment_config.json', config)
    receipt['stages'][1]['inputs'] += pins([config_file])
    command([sys.executable, emitter, '--config', config_file, '--context', '256',
             '--output', layout_file], 'layout')
    result = json.loads(layout_file.read_text())
    em.validate_layout(result)
    if result['context_length'] != 256 or result['model']['vocab_size'] != 8192:
        raise ValueError('wrong layout geometry')
    return [config_file, layout_file]

def build_rom():
    from scripts import emit_deployment_layout_v1 as em
    layout = json.loads(layout_file.read_text())
    synthetic = em.build_synthetic(layout, build, toolchain, repo_root=root)
    write(build / 'synthetic_build_receipt.json', synthetic)
    # Reuse B07's linker reservations/crash handler and replace only its no-op main.
    (build / 'main.c').write_text('''#include <libdragon.h>
#include "crash_recovery.h"
volatile uint32_t t64_dryrun_boot_marker;
int main(void) {
    t64_crash_recovery_install();
    *(volatile uint32_t *)0xA4400000u = 0;
    *(volatile uint32_t *)((uintptr_t)&t64_dryrun_boot_marker | 0xA0000000u) = 0x54363442u;
    for (;;) { __asm__ volatile ("nop"); }
}
''')
    # Rebuild the image too: rapid successive builds on the asset filesystem
    # have relinked the ELF without refreshing the existing .z64 (positive-v5).
    command(['make', 'V=1', '-B', '-j2', 'all'], 'rom_build', cwd=build)
    command([toolchain / 'bin/mips64-elf-nm', '-n', build / 'obj/synthetic_base.elf'], 'rom_symbols')
    symbol = re.search(r'^([0-9a-fA-F]+)\s+\w\s+t64_dryrun_boot_marker$',
                       (out / 'rom_symbols.stdout').read_text(), re.M)
    if not symbol:
        raise ValueError('boot marker symbol absent')
    receipt['boot_marker_address'] = int(symbol[1], 16) & 0x1fffffff
    command([toolchain / 'bin/mips64-elf-objdump', '-d', build / 'obj/synthetic_base.elf'], 'rom_disassembly')
    base_rom = build / 'synthetic_base.z64'
    if base_rom.stat().st_size > layout['rom']['prefix_bytes']:
        raise ValueError('base ROM exceeds prefix')
    # Materialize gaps, then replace every placeholder segment with real exporter bytes.
    shutil.copyfile(build / 'synthetic.z64', rom)
    with rom.open('r+b') as image:
        image.write(base_rom.read_bytes())
        for segment in layout['rom']['segments']:
            source = records / (segment['asset_id'] + '.bin')
            with source.open('rb') as src:
                src.seek(segment['asset_offset_bytes'])
                image.seek(segment['offset_bytes'])
                remaining = segment['size_bytes']
                while remaining:
                    data = src.read(min(1048576, remaining))
                    if not data:
                        raise ValueError('short exporter asset: ' + str(source))
                    image.write(data)
                    remaining -= len(data)
    # B08 requires full, contiguous coverage including padding and reserved gaps.
    segments = []
    cursor = 0
    with rom.open('rb') as image:
        import hashlib
        def segment_pin(name, start, length):
            image.seek(start)
            h = hashlib.sha256()
            remaining = length
            while remaining:
                data = image.read(min(1048576, remaining))
                if not data:
                    raise ValueError('short built ROM')
                h.update(data)
                remaining -= len(data)
            return dict(name=name, offset=start, length=length, sha256=h.hexdigest())
        for s in layout['rom']['segments']:
            if s['offset_bytes'] > cursor:
                segments.append(segment_pin('gap_' + str(cursor), cursor, s['offset_bytes'] - cursor))
            segments.append(segment_pin(s['id'], s['offset_bytes'], s['stored_bytes']))
            cursor = s['offset_bytes'] + s['stored_bytes']
        if cursor < rom.stat().st_size:
            segments.append(segment_pin('tail', cursor, rom.stat().st_size - cursor))
    write(manifest_file, dict(rom_bytes=rom.stat().st_size, rom_sha256=sha(rom), segments=segments,
        exporter_manifest_sha256=sha(records / 'manifest.json'), layout_sha256=sha(layout_file)))
    return [rom, manifest_file, build / 'synthetic_build_receipt.json', build / 'main.c',
            build / 'Makefile', build / 'obj/synthetic_base.elf', out / 'rom_disassembly.stdout']

def readback():
    shutil.copyfile(rom, mock)
    if args.corrupt_segment:
        s = json.loads(layout_file.read_text())['rom']['segments'][0]
        with mock.open('r+b') as image:
            image.seek(s['offset_bytes'])
            byte = image.read(1)
            image.seek(s['offset_bytes'])
            image.write(bytes([byte[0] ^ 1]))
        write(out / 'corruption.json', dict(segment=s['id'], offset=s['offset_bytes'], xor=1))
    receipt['stages'][3]['inputs'] += pins([mock])
    command([sys.executable, verifier, manifest_file, rom, '--dry-run', '--readback', mock], 'readback_verify')
    result = json.loads((out / 'readback_verify.stdout').read_text())
    if result.get('passed') is not True or result.get('mode') != 'dry-run':
        raise ValueError('readback did not report a dry-run pass')
    return [mock, out / 'readback_verify.stdout', out / 'readback_verify.stderr']

def boot():
    source = out / 'ares_boot.cpp'
    source.write_text(r'''
#include <n64/n64.hpp>
#include <mia/mia.hpp>
#include <cstdio>
#include <cstdlib>
#include <vector>
struct Headless : ares::Platform {
    std::shared_ptr<mia::Pak> firmware, game;
    auto pak(ares::Node::Object node) -> std::shared_ptr<vfs::directory> override {
        return node->name() == "Nintendo 64" ? firmware->pak : game->pak;
    }
};
int main(int argc, char** argv) {
    if(argc != 3) return 2;
    Headless host;
    ares::platform = &host;
    host.firmware = mia::System::create("Nintendo 64");
    host.game = mia::Medium::create("Nintendo 64");
    if(host.firmware->load() != successful || host.game->load(argv[1]) != successful) return 3;
    using namespace ares::Nintendo64;
    option("Enable GPU acceleration", false);
    option("Expansion Pak", true);
    option("Homebrew Mode", true);
    option("Deterministic Entropy", true);
    ares::Node::System root;
    if(!load(root, "[Nintendo] Nintendo 64 (NTSC)")) return 4;
    auto slot = root->find<ares::Node::Port>("Cartridge Slot");
    if(!slot) return 5;
    slot->allocate(); slot->connect(); root->power(false);
    // This pinned ares core leaves hidden RDRAM null when Vulkan is disabled,
    // although CPU stores still update it. Supply CPU-only backing and finish
    // deferred renderer initialization before running any guest instruction.
    vulkan.load(root);
    std::vector<u8> hidden(rdram.ram.size / 2, 0);
    rdram.hidden.data = hidden.data();
    unsigned address = std::strtoul(argv[2], nullptr, 10);
    for(unsigned frame=0; frame<600; ++frame) {
        // System::run would repeat deferred Vulkan setup and clear hidden.data.
        // It otherwise only calls CPU::main, so use that CPU-only entry here.
        cpu.main();
        if(static_cast<Memory::Writable&>(rdram.ram).read<Word>(address) == 0x54363442u) {
            std::printf("ARES_HEADLESS_BOOT_PASS marker=54363442 frame=%u\n", frame);
            root->unload();
            return 0;
        }
    }
    std::fprintf(stderr, "ares guest boot marker absent pc=%08x sp=%08x marker=%08x\n",
        (unsigned)cpu.ipu.pc, (unsigned)cpu.ipu.r[29].u64,
        (unsigned)static_cast<Memory::Writable&>(rdram.ram).read<Word>(address));
    root->unload();
    return 6;
}
''')
    ninja = (ares / 'build_t64/build.ninja').read_text().splitlines()
    def block(prefix):
        start = next(i for i, line in enumerate(ninja) if line.startswith(prefix))
        values = {}
        for line in ninja[start + 1:]:
            if not line.startswith('  '):
                break
            key, _, value = line.strip().partition(' = ')
            values[key] = value
        return values
    obj = block('build ares/CMakeFiles/ares.dir/n64/rsp/rsp.cpp.o:')
    link = block('build desktop-ui/ares.app/Contents/MacOS/ares:')
    executable = out / 'ares_boot'
    write(out / 'host_target.json', dict(machine=platform.machine(), system=platform.system(),
        cpu=subprocess.check_output(['sysctl', '-n', 'machdep.cpu.brand_string'], text=True).strip(),
        compiler=subprocess.check_output(['clang++', '--version'], text=True).splitlines()[0],
        flags=['-O3', '-mcpu=native', '-DNDEBUG', '-Wl,-dead_strip'], gpu_enabled=False,
        hidden_rdram='CPU vector; no RDP rendering'))
    receipt['stages'][4]['inputs'] += pins([source, out / 'host_target.json'])
    argv = ['clang++', '-std=c++20', '-O3', '-mcpu=native', '-DNDEBUG', '-fwrapv', '-fno-strict-aliasing',
        '-fno-char8_t', '-Wno-deprecated-declarations', '-Wno-parentheses', '-DMIA_LIBRARY',
        '-I' + str(ares), *shlex.split(obj['DEFINES']), *shlex.split(obj['INCLUDES']), str(source),
        'nall/nall/CMakeFiles/nall.dir/nall.cpp.o', 'nall/nall/CMakeFiles/nall.dir/sljitAllocator.cpp.o',
        *shlex.split(link['LINK_LIBRARIES']), *shlex.split(link['LINK_PATH']),
        '-Wl,-rpath,' + str(ares / '.deps/ares-deps-macos-universal/lib'), '-Wl,-dead_strip', '-o', str(executable)]
    command(argv[:1] + ['-###'] + argv[1:], 'ares_effective_target', cwd=ares / 'build_t64')
    command(argv, 'ares_compile', cwd=ares / 'build_t64')
    command(['file', executable], 'ares_architecture')
    command(['otool', '-tv', executable], 'ares_disassembly')
    command([executable, rom, str(receipt['boot_marker_address'])], 'ares_headless_boot', cwd=out, timeout=60)
    if 'ARES_HEADLESS_BOOT_PASS' not in (out / 'ares_headless_boot.stdout').read_text():
        raise ValueError('missing positive guest boot evidence')
    return [executable, source, out / 'host_target.json', out / 'ares_architecture.stdout',
        out / 'ares_disassembly.stdout', out / 'ares_effective_target.stderr',
        out / 'ares_headless_boot.stdout', out / 'ares_headless_boot.stderr']

try:
    receipt['source_revision'] = os.environ.get('T64_DRYRUN_SOURCE_REVISION') or subprocess.check_output(
        ['git', '-C', root, 'rev-parse', '--short', 'HEAD'], text=True).strip()
    stage(0, [Path(__file__) if __file__ != '<stdin>' else root / 'scripts/demo_dryrun_sco292_v1.sh', exporter], export)
    stage(1, [emitter, records / 'manifest.json'], layout)
    stage(2, [layout_file, records / 'manifest.json'] + sorted(records.glob('*.bin')), build_rom)
    stage(3, [verifier, manifest_file, rom], readback)
    stage(4, [rom, manifest_file, out / 'readback_verify.stdout', ares / 'build_t64/build.ninja',
        ares / 'build_t64/ares/libares.a', ares / 'build_t64/mia/libmia.a'], boot)
    receipt['passed'] = True
    save()
    print('PASS: five-stage HOST/EMULATOR dry-run; receipt=' + str(out / 'receipt.json'))
except Exception as error:
    receipt['passed'] = False
    receipt['error'] = str(error)
    save()
    failed = next((s['stage'] for s in receipt['stages'] if s['status'] == 'fail'), 'preflight')
    print(f'FAIL at {failed}: {error}; receipt={out / "receipt.json"}', file=sys.stderr)
    sys.exit(1)
PY
