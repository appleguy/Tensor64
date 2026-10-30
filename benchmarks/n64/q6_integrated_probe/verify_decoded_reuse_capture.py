#!/usr/bin/env python3
"""Strict offline verifier for a future Q6 decoded-reuse PHYS capture."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess

from verify_capture import CAPTURE_BYTES, MAGIC, fnv, parse, preregistered_state_comparator, summarize

HERE = Path(__file__).resolve().parent
PRIVATE_BUILD = Path('/Volumes/Vault/Agentic/Tensor64/working/q6_decoded_reuse')


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def read_json(path: Path) -> dict:
    value = json.loads(path.read_text(encoding='utf-8'))
    require(isinstance(value, dict), f'{path}: expected JSON object')
    return value


def verify_files(capture_path: Path, run_path: Path, receipt_path: Path) -> dict:
    run = read_json(run_path)
    receipt = read_json(receipt_path)
    capture = capture_path.read_bytes()
    root = HERE.parents[2]
    require(receipt.get('schema') == 'tensor64.q6-decoded-reuse-build.v1', 'build receipt schema')
    require(receipt.get('domain') == 'HOST' and receipt.get('data_status') == 'UNCLEAN',
            'build receipt must identify HOST / UNCLEAN')
    require(receipt.get('independent_review') is False and receipt.get('calibration_eligible') is False,
            'build receipt review/calibration flags')
    receipt_dir = receipt_path.resolve().parent
    registered_root = PRIVATE_BUILD.resolve()
    require(receipt_path.name == 'build_receipt.json' and (
        receipt_dir == registered_root or
        (receipt_dir.parent == registered_root and receipt_dir.name.startswith('build-'))),
        'build receipt is outside the private candidate directory or versioned child')

    source_inventory = receipt.get('source_sha256')
    require(isinstance(source_inventory, dict) and source_inventory, 'missing source inventory')
    for name, expected in source_inventory.items():
        rel = Path(name)
        require(not rel.is_absolute() and '..' not in rel.parts, 'invalid source inventory path')
        private_source = receipt_dir / 'source' / rel
        require(private_source.is_file() and sha(private_source.read_bytes()) == expected,
                'private source snapshot hash: ' + name)
        committed = subprocess.run(['git', '-C', str(root), 'show', f"{receipt['source_commit']}:{name}"],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        require(committed.returncode == 0 and sha(committed.stdout) == expected,
                'committed source hash: ' + name)
    build_id = sha(json.dumps(source_inventory, sort_keys=True, separators=(',', ':')).encode())
    require(receipt.get('build_id') == build_id, 'build ID does not bind candidate sources')

    artifacts = receipt.get('artifacts')
    require(isinstance(artifacts, dict), 'missing artifact inventory')
    rom_path = receipt_dir / 'q6_integrated.z64'
    rom = rom_path.read_bytes()
    require(len(rom) == 4_194_304 and sha(rom) == artifacts['q6_integrated.z64']['sha256'],
            'candidate ROM hash/size')
    require(artifacts['q6_integrated.z64']['bytes'] == len(rom), 'candidate ROM byte count')
    require(run.get('rom_sha256') == sha(rom), 'run receipt ROM hash')

    prereg_path = receipt_dir / 'decoded_reuse_preregistration.json'
    prereg_raw = prereg_path.read_bytes()
    prereg = json.loads(prereg_raw)
    prereg_sha = sha(prereg_raw)
    require(prereg.get('schema') == 'tensor64.q6-decoded-reuse-prereg.v1', 'candidate preregistration schema')
    require(prereg_sha == receipt.get('preregistration_sha256') == run.get('preregistration_sha256'),
            'candidate preregistration binding')
    require((receipt_dir / 'decoded_reuse_preregistration.sha256').read_text().split()[0] == prereg_sha,
            'candidate preregistration pin')
    comparator = preregistered_state_comparator()
    require(prereg.get('state_comparator') == comparator, 'state comparator preregistration/hash')
    require(run.get('state_comparator_sha256') == comparator['comparator_sha256'],
            'run state comparator hash')
    helpers = prereg.get('host_helpers_sha256')
    require(isinstance(helpers, dict) and run.get('helpers_sha256') == helpers,
            'host helper receipt binding')
    for name, expected in helpers.items():
        committed = subprocess.run(['git', '-C', str(root), 'show', f"{receipt['source_commit']}:{name}"],
                                   stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=False)
        require(re.fullmatch(r'[0-9a-f]{64}', str(expected)) is not None and
                committed.returncode == 0 and sha(committed.stdout) == expected,
                'host helper hash: ' + name)
    external = prereg.get('external_helpers')
    require(isinstance(external, dict) and run.get('external_helpers') == external,
            'external helper receipt binding')
    for name, row in external.items():
        path = Path(row['path']).expanduser()
        require(path.is_file() and sha(path.read_bytes()) == row['sha256'], 'external helper hash: ' + name)

    require(run.get('schema') == 'tensor64.q6-decoded-reuse-run.v1', 'candidate run receipt schema')
    require(run.get('domain') == 'PHYS' and run.get('data_status') == 'UNCLEAN', 'run domain/UNCLEAN')
    require(run.get('capture_path') == capture_path.name and run.get('raw_sha256') == sha(capture) and
            run.get('capture_sha256') == sha(capture) and run.get('raw_bytes') == len(capture),
            'raw capture receipt binding')
    require(run.get('build_receipt_sha256') == sha(receipt_path.read_bytes()), 'build receipt binding')
    registered = datetime.fromisoformat(prereg['registered_at_utc'].replace('Z', '+00:00'))
    started = datetime.fromisoformat(run['started_at_utc'].replace('Z', '+00:00'))
    require(registered.tzinfo is not None and started.tzinfo is not None and registered < started,
            'preregistration does not precede the physical run')
    for key in ('lock_receipt_ref', 'operator_session_ref', 'console_id', 'cart_id',
                'expansion_pak_id', 'quiet_window_ref', 'park_restore_ref'):
        require(isinstance(run.get(key), str) and bool(run[key].strip()), 'missing provenance ' + key)

    readback_path = run_path.parent / run['rom_readback_path']
    readback = readback_path.read_bytes()
    require(sha(readback) == run.get('rom_readback_raw_sha256') and len(readback) == len(rom),
            'raw ROM readback hash/size')
    lo, hi = 0x200000, 0x200000 + CAPTURE_BYTES
    require(capture == readback[lo:hi], 'capture differs from ROM readback payload')
    normalized = bytearray(readback)
    normalized[lo:hi] = rom[lo:hi]
    normalized_path = run_path.parent / run['rom_readback_normalized_path']
    normalized_saved = normalized_path.read_bytes()
    require(bytes(normalized) == rom == normalized_saved and sha(normalized_saved) == run.get('rom_readback_sha256'),
            'ROM readback differs outside the capture payload')

    require(prereg.get('candidate_kernel', {}).get('active_M') == [2, 4] and
            prereg.get('candidate_kernel', {}).get('fallback_M') == [1, 8],
            'candidate reuse/fallback scope changed')
    parsed = parse(capture, json.loads((HERE / 'oracle.json').read_text()), schedule='A_R')
    require(parsed['build_id'] == build_id and parsed['run_token'] == run.get('run_token'),
            'capture build/token binding')
    require(parsed['addresses'] == receipt.get('buffers_physical24'), 'capture linked addresses')
    usb = (run_path.parent / run['usb_path']).read_bytes()
    session = run.get('runner_session_id', '')
    require(re.fullmatch(r'[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}',
                         session) is not None, 'runner UUID')
    require(usb.splitlines()[0] == b'T64RUNNER,SESSION,id=' + session.encode() and
            usb.count(b'T64RUNNER,SESSION,id=') == 1 and sha(usb) == run.get('usb_sha256'),
            'marker-bound USB capture')
    expected_done = (f"T64QI,DONE,build={build_id},token={parsed['run_token']},"
                     f"ok=1,cases=672,bytes={CAPTURE_BYTES},saved=1").encode()
    expected_start = f"T64QI,START,build={build_id},token={parsed['run_token']}".encode()
    lines = usb.splitlines()
    require(lines.count(expected_done) == 1 and lines.count(expected_start) == 1 and
            lines.index(expected_start) < lines.index(expected_done), 'missing or misordered Q6 completion record')

    mailbox = (run_path.parent / run['mailbox_path']).read_bytes()
    save = (run_path.parent / run['mailbox_source_path']).read_bytes()
    require(len(mailbox) == 32 and sha(mailbox) == run.get('mailbox_sha256'), 'SRAM mailbox hash/size')
    require(len(save) == run.get('mailbox_source_bytes') and sha(save) == run.get('mailbox_source_sha256') and
            save[:32] == mailbox, 'save readback binding')
    words = struct.unpack('>8I', mailbox)
    require(words == (MAGIC, int(parsed['run_token'][:8], 16), int(parsed['run_token'][8:], 16), 1,
                     parsed['checksum'], CAPTURE_BYTES, fnv(mailbox[:24]), (~MAGIC) & 0xffffffff),
            'mailbox generation binding')
    park = (run_path.parent / run['park_rom_readback_path']).read_bytes()
    require(sha(park) == run.get('park_rom_readback_sha256') == run.get('park_rom_sha256') ==
            external['park_rom']['sha256'], 'park ROM readback hash')

    result = summarize(parsed)
    result.update({'domain': 'PHYS', 'data_status': 'UNCLEAN', 'capture_sha256': sha(capture),
                   'rom_sha256': sha(rom), 'run_token': parsed['run_token'],
                   'strict_capture_verified': True, 'physical_acceptance': False,
                   'note': 'Integrity verification only; no performance or clean-data claim.'})
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    try:
        result = verify_files(args.capture, args.run, args.build)
    except (ValueError, KeyError, IndexError, OSError, UnicodeError, struct.error) as exc:
        parser.exit(2, 'REJECTED: ' + str(exc) + '\n')
    text = json.dumps(result, indent=2, sort_keys=True) + '\n'
    if args.output:
        args.output.write_text(text, encoding='utf-8')
    else:
        print(text, end='')


if __name__ == '__main__':
    main()
