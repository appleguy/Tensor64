#!/usr/bin/env python3
"""Pinned lever9 A/B/B/A runner; local preflight only unless --execute is given.

sc64-run --mode abba --lever lever9 invokes this entry point with --execute.
The coding lane must never pass --execute. No hardware module is imported
until ROM/source/bank pins and all local prerequisites have been checked.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import statistics
import sys

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PRIVATE = Path('/Volumes/NVM/Tensor64-Private/working/b-vi34-sft-rom')
BANK = PRIVATE / 'exp-e1/sol11_bank.bin'
EXPECTED = PRIVATE / 'expected-t75.txt'
VERIFY_ROM = PRIVATE / 'sd_verify_build/sd_file_verify.z64'
BANK_SHA = 'ab2179bc8beaee0e460eed67199647ee2a99a279d41a135053617fe063205cdc'
EXPECTED_SHA = 'b897aa0165ea44a75c0929b1402359ccb2b1c41dd2f9b95e1e3a89823b7930dd'
HARD_LIMIT = 8357228
STRICT_LIMIT = 7597480
WEIGHT_BYTES_PER_TOKEN = 13786880
EXTRA_RING_BYTES = 685184
EXTRA_LINKED_BYTES = 368
EXTRA_RDRAM_BYTES = EXTRA_RING_BYTES + EXTRA_LINKED_BYTES
HZ = 46875000
ORDER = (('A1', 'A'), ('B1', 'B'), ('B2', 'B'), ('A2', 'A'))
GUARD = 'T64BENCH,G3_MEMORY_GUARD,checks=255,heap=ok,stack=ok'
GEOMETRY = dict(front_slots=3, tail_slots=4, expert_slots=3,
                front_bytes=198144, tail_bytes=685184, expert_bytes=495360,
                ring_bytes=4821248)


def sha256(filename: Path) -> str:
    digest = hashlib.sha256()
    with filename.open('rb') as source:
        for block in iter(lambda: source.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def fields(line: str, kind: str) -> dict[str, str]:
    prefix = f'T64BENCH,{kind},'
    if not line.startswith(prefix):
        raise ValueError(f'missing {kind} record')
    pairs = [piece.split('=', 1) for piece in line[len(prefix):].split(',')]
    if any(len(pair) != 2 for pair in pairs):
        raise ValueError(f'malformed {kind} record')
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError(f'duplicate {kind} fields')
    return result


def validate_arm(arm: str, pin: dict, override: Path | None) -> tuple[Path, str]:
    build = (HERE / pin['build']).resolve()
    if not build.is_relative_to(HERE) or build.name != 'g5l2':
        raise ValueError(f'{arm}: pinned build must be a lever9 g5l2 directory')
    if override is not None and override.resolve() != build:
        raise ValueError(f'{arm}: build override differs from BUILD_LOCK.json')
    rom_hash = pin['rom_sha256']
    if not isinstance(rom_hash, str) or not re.fullmatch('[0-9a-f]{64}', rom_hash):
        raise ValueError(f'{arm}: missing or invalid ROM SHA pin')
    rom = build / 'x5v6_g5l2.z64'
    if sha256(rom) != rom_hash:
        raise ValueError(f'{arm}: ROM SHA differs from BUILD_LOCK.json')
    meta = json.loads((build / 'manifest.json').read_text())
    if meta['rom_sha256'] != rom_hash or meta['rom_bytes'] != rom.stat().st_size:
        raise ValueError(f'{arm}: manifest ROM identity mismatch')
    if meta['rdram_limit_bytes'] != HARD_LIMIT:
        raise ValueError(f'{arm}: hard RDRAM limit changed')
    runtime = meta['g3_runtime']
    enabled = arm == 'B'
    if (runtime.get('synthetic') is not False or
            runtime.get('runtime_guard') is not True or
            runtime.get('physical_sd_case_only') is not True or
            runtime.get('sampler') != 't75-q6-rep13-full-history-v1' or
            bool(runtime.get('release_schedule', False)) != enabled):
        raise ValueError(f'{arm}: guarded trained physical T75 configuration mismatch')
    if enabled and (runtime.get('ring_layout') != 'prefix3-tail4-expert3' or
                    runtime.get('pi_phases_per_load') != 3):
        raise ValueError('B: release topology or phase count mismatch')
    if meta['geometry']['layer_bytes_sum_per_token'] != WEIGHT_BYTES_PER_TOKEN:
        raise ValueError(f'{arm}: canonical weight traffic changed')
    receipt = json.loads((build.parent / 'lever9-build.json').read_text())
    if receipt['enabled'] is not enabled or receipt['rom_sha256'] != rom_hash:
        raise ValueError(f'{arm}: build receipt does not identify pinned ROM')
    source = build / 'source/benchmarks/n64/e2e_decoder_v1'
    required = {'main.c', 'x5v6_ring_sched.h', 'x5v6_chain.h', 'e2e_core.c', 'e2e_core.h'}
    if set(receipt['compiled_source_sha256']) != required:
        raise ValueError(f'{arm}: incomplete compiled-source receipt')
    if pin.get('compiled_source_sha256') != receipt['compiled_source_sha256']:
        raise ValueError(f'{arm}: compiled-source receipt differs from BUILD_LOCK.json')
    for name, digest in receipt['compiled_source_sha256'].items():
        if sha256(source / name) != digest:
            raise ValueError(f'{arm}: compiled source drift: {name}')
    main = (source / 'main.c').read_text()
    if 'chain.max_in_flight != 1 || chain.in_flight != 0' not in main:
        raise ValueError(f'{arm}: successful DONE no longer enforces one in-flight DMA')
    if f'stream.transfers != stream.total_loads * {3 if enabled else 2}u' not in main:
        raise ValueError(f'{arm}: successful DONE no longer enforces phase accounting')
    return build, rom_hash


def preflight(output: Path, build_a: Path | None = None,
              build_b: Path | None = None) -> dict:
    if output.exists():
        raise ValueError(f'output root already exists: {output}')
    lock = json.loads((HERE / 'BUILD_LOCK.json').read_text())
    if (lock.get('schema') != 'lever9-build-lock-v1' or
            set(lock.get('arms', {})) != {'A', 'B'} or
            lock.get('bank_sha256') != BANK_SHA or
            lock.get('expected_t75_sha256') != EXPECTED_SHA or
            lock.get('rdram_limit_bytes') != HARD_LIMIT):
        raise ValueError('invalid BUILD_LOCK.json; pins must be written after verification')
    builds = {arm: validate_arm(arm, lock['arms'][arm], override)
              for arm, override in (('A', build_a), ('B', build_b))}
    if sha256(HERE / 'off-reference.z64') != builds['A'][1]:
        raise ValueError('default-off ROM does not match the same-path canonical reference')
    for filename, digest in ((BANK, BANK_SHA), (EXPECTED, EXPECTED_SHA)):
        if sha256(filename) != digest:
            raise ValueError(f'pinned asset SHA mismatch: {filename}')
    if not VERIFY_ROM.is_file():
        raise FileNotFoundError(VERIFY_ROM)
    metas = [json.loads((build / 'manifest.json').read_text()) for build, _ in builds.values()]
    if metas[0]['g3_runtime']['dom1_timing'] != metas[1]['g3_runtime']['dom1_timing']:
        raise ValueError('A/B cartridge timing differs')
    expected = [line.split() for line in EXPECTED.read_text().splitlines() if line.strip()]
    if len(expected) != 128:
        raise ValueError('expected T75 must contain 128 records')
    return dict(builds=builds, expected=expected)


def validate_result(row: dict, telemetry: str, arm: str, expected: list) -> dict:
    if (row.get('passed') is not True or row.get('physical') is not True or
            row.get('synthetic_untrained') is not False or
            row.get('errors') or row.get('mismatches') or row.get('runtime_guard') != GUARD):
        raise ValueError(f'{arm}: failed physical/parity/guard result')
    tokens = row.get('tokens', [])
    if len(tokens) != 128 or len(expected) != 128:
        raise ValueError(f'{arm}: exactly 128 token records required')
    times = []
    for index, (token, host) in enumerate(zip(tokens, expected)):
        if (int(token['index']) != index or int(host[0]) != index or
                int(token['input']) != int(host[1]) or int(token['id']) != int(host[2]) or
                token['crc'].lower() != host[3].lower()):
            raise ValueError(f'{arm}: token/CRC mismatch at {index}')
        if int(token['ticks_per_sec']) != HZ or int(token['total_ticks']) <= 0:
            raise ValueError(f'{arm}: invalid per-token timing at {index}')
        times.append(1000 * int(token['total_ticks']) / HZ)
    done = fields(row['done'], 'G3_SUSTAINED_DONE')
    phases = 3 if arm == 'B' else 2
    if any(int(done[key]) != value for key, value in
           dict(tokens=128, prompt=128, kv_positions=255, synthetic=0).items()):
        raise ValueError(f'{arm}: incomplete trained sustained run')
    loads = int(done['kv_positions']) * 10
    if int(done['transfers']) != loads * phases:
        raise ValueError(f'{arm}: wrong total weight PI descriptor count')
    peak = int(done['rdram_highwater_bytes'])
    if not 0 < peak <= HARD_LIMIT:
        raise ValueError(f'{arm}: hard RDRAM high-water exceeded: {peak}')
    if arm == 'B':
        accounts = [line for line in telemetry.splitlines()
                    if line.startswith('T64BENCH,G3_RING_RELEASE_ACCOUNT,')]
        if len(accounts) != 1:
            raise ValueError('B: missing or duplicate release-account record')
        account = fields(accounts[0], 'G3_RING_RELEASE_ACCOUNT')
        checks = dict(GEOMETRY, loads=loads, transfers=loads * phases,
                      pi_bytes=int(done['kv_positions']) * WEIGHT_BYTES_PER_TOKEN,
                      max_in_flight=1, in_flight=0)
        if any(int(account.get(key, -1)) != value for key, value in checks.items()):
            raise ValueError('B: ring/byte/lease accounting mismatch')
    return dict(ms_per_token=statistics.mean(times),
                median_ms=statistics.median(times), last32_ms=statistics.mean(times[-32:]),
                token_count=128, crc_exact=True, guards=255,
                rdram_highwater_bytes=peak, strict_tier_exceeded=peak > STRICT_LIMIT,
                weight_pi_descriptors_per_token=10 * phases,
                weight_bytes_per_token=WEIGHT_BYTES_PER_TOKEN,
                max_dma_in_flight_enforced_in_guest=1,
                physical_pi_exclusive_utilization_percent=None)


def summarize(results: list[dict]) -> dict:
    a = [row for row in results if row['arm'] == 'A']
    b = [row for row in results if row['arm'] == 'B']
    a_ms = statistics.mean(row['ms_per_token'] for row in a)
    b_ms = statistics.mean(row['ms_per_token'] for row in b)
    saved = a_ms - b_ms
    peak_delta = max(row['rdram_highwater_bytes'] for row in b) - max(row['rdram_highwater_bytes'] for row in a)
    pairs = {left['run'] + '-' + right['run']: left['ms_per_token'] - right['ms_per_token']
             for left, right in zip(a, b)}
    tail_ok = statistics.mean(row['last32_ms'] for row in b) <= statistics.mean(row['last32_ms'] for row in a)
    return dict(order='ABBA', runs=results, physical=True, session='one outer sc64_session',
                control_ms_per_token=a_ms, candidate_ms_per_token=b_ms,
                saved_ms_per_token=saved, paired_saved_ms=pairs,
                allocated_extra_ring_bytes=EXTRA_RING_BYTES,
                linked_static_extent_delta_bytes=EXTRA_LINKED_BYTES,
                total_extra_rdram_bytes=EXTRA_RDRAM_BYTES,
                observed_peak_delta_bytes=peak_delta,
                saved_ms_per_extra_rdram_kB=saved / (EXTRA_RDRAM_BYTES / 1000),
                saved_ms_per_extra_rdram_KiB=saved / (EXTRA_RDRAM_BYTES / 1024),
                saved_ms_per_extra_allocated_kB=saved / (EXTRA_RING_BYTES / 1000),
                saved_ms_per_extra_allocated_KiB=saved / (EXTRA_RING_BYTES / 1024),
                saved_ms_per_extra_observed_kB=saved / (peak_delta / 1000) if peak_delta > 0 else None,
                acceptance_pass=b_ms <= 750 and all(value > 0 for value in pairs.values()) and tail_ok,
                tail_nonregression=tail_ok,
                pi_window_warning='Software PI window includes ownership idle; exclusive utilization is unmeasured.')


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--build-a', type=Path, help='must match A build path in BUILD_LOCK.json')
    parser.add_argument('--build-b', type=Path, help='must match B build path in BUILD_LOCK.json')
    parser.add_argument('--execute', action='store_true', help='HARDWARE SEAT ONLY: upload, run and park SC64')
    args = parser.parse_args()
    output = args.output_root.resolve()
    setup = preflight(output, args.build_a, args.build_b)
    for run, arm in ORDER:
        build, digest = setup['builds'][arm]
        print(f'{run}: {build} SHA={digest[:8]} -> {output / run}')
    if not args.execute:
        print('PREFLIGHT PASS: local files only; console untouched')
        return
    sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'benchmarks/n64/g3_champ16k_runtime_v1')]
    from sc64_lock import sc64_session
    import run_sustained_physical as runner
    output.mkdir(parents=True, exist_ok=False)
    results = []
    with sc64_session('lever9-ABBA', wait_timeout=3600, hold_timeout=9600,
                      preflight_ping=True, teardown_reboot=True):
        for run, arm in ORDER:
            build, digest = setup['builds'][arm]
            if sha256(build / 'x5v6_g5l2.z64') != digest:
                raise ValueError(f'{run}: ROM changed after preflight')
            old_argv = sys.argv
            try:
                sys.argv = [str(runner.__file__), '--build', str(build),
                            '--verify-rom', str(VERIFY_ROM), '--bank', str(BANK),
                            '--bank-sha256', BANK_SHA, '--expected', str(EXPECTED),
                            '--output', str(output / run), '--verify-timeout', '1200',
                            '--hold-timeout', '3600', '--wait-timeout', '60']
                runner.main()
            finally:
                sys.argv = old_argv
            row = json.loads((output / run / 'result.json').read_text())
            telemetry = (output / run / 'telemetry.txt').read_text()
            measured = validate_result(row, telemetry, arm, setup['expected'])
            results.append(dict(run=run, arm=arm, rom_sha256=digest, **measured))
            print(f'{run}: {measured["ms_per_token"]:.6f} ms/token; exact=128/128 guards=255/255', flush=True)
        (output / 'ABBA_SUMMARY.json').write_text(json.dumps(summarize(results), indent=2) + '\n')
    print(f'ABBA COMPLETE; parked; results: {output}', flush=True)


if __name__ == '__main__':
    main()
