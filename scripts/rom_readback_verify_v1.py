#!/usr/bin/env python3
"""Verify a staged SC64 image without uploading or launching it.

Manifest JSON: {"rom_bytes": N, "rom_sha256": "<sha256>", "segments":
[{"name": "...", "offset": 0, "length": N, "sha256": "<sha256>"}]}.
Segments must cover the entire ROM exactly once. Existing build manifests with
rom_bytes and rom_sha256 may omit segments (the whole image is one segment).
--dry-run --readback FILE checks a saved/mock dump and never opens a device.
Hardware mode requires --readback-output, which must not already exist; the
raw dump is preserved there. It acquires the repository's SC64 session itself.
This verifier does not establish that the guest is idle or sequence a launch.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import sc64_lock

CHUNK = 1024 * 1024
MAX_ROM = 64 * 1024 * 1024
DEPLOYER = Path(__file__).resolve().parent.parent / "dist/summercart64_payload/host-tools/sc64deployer"


def digest_ok(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def manifest_segments(manifest):
    if not isinstance(manifest, dict):
        raise ValueError("manifest must be an object")
    size, pin = manifest.get("rom_bytes"), manifest.get("rom_sha256")
    if type(size) is not int or not 0 < size <= MAX_ROM or not digest_ok(pin):
        raise ValueError("invalid rom_bytes or rom_sha256")
    segments = manifest.get("segments", [{"name": "rom", "offset": 0, "length": size, "sha256": pin}])
    if not isinstance(segments, list) or not segments:
        raise ValueError("segments must be a nonempty list")
    cursor, names = 0, set()
    for segment in segments:
        if not isinstance(segment, dict):
            raise ValueError("invalid segment")
        name, offset, length, digest = (segment.get(k) for k in ("name", "offset", "length", "sha256"))
        if (not isinstance(name, str) or not name or name in names or
                type(offset) is not int or offset != cursor or type(length) is not int or
                length <= 0 or offset + length > size or not digest_ok(digest)):
            raise ValueError("invalid, overlapping, out-of-order or incomplete segment")
        names.add(name)
        cursor += length
    if cursor != size:
        raise ValueError("segments must cover the entire ROM")
    return size, pin, segments


def hash_range(source, length):
    h = hashlib.sha256()
    remaining = length
    while remaining:
        data = source.read(min(CHUNK, remaining))
        if not data:
            raise ValueError("short read")
        h.update(data)
        remaining -= len(data)
    return h.hexdigest()


def verify_file(path, size, pin, segments):
    with path.open("rb") as source:
        if source.seek(0, 2) != size:
            raise ValueError(f"{path}: wrong length (short or extra read)")
        source.seek(0)
        actual = hash_range(source, size)
        if actual != pin:
            raise ValueError(f"{path}: ROM SHA-256 mismatch")
        results = []
        for segment in segments:
            source.seek(segment["offset"])
            actual = hash_range(source, segment["length"])
            if actual != segment["sha256"]:
                raise ValueError(f"{path}: segment {segment['name']} SHA-256 mismatch")
            results.append({"name": segment["name"], "sha256": actual})
        return results


def require_session(session):
    # Environment variables alone are not proof of ownership. The active object
    # and its open lock descriptor must belong to this process's session manager.
    with sc64_lock._session_state_lock:
        if (session is None or session is not sc64_lock._active_session_obj or
                sc64_lock._active_session_depth < 1 or session.lock_fp.closed):
            raise sc64_lock.SC64LockError("an active SC64 session is required")


def dump_cartridge(session, size, output):
    require_session(session)
    if output.exists() or output.is_symlink():
        raise FileExistsError(output)
    cmd = [str(DEPLOYER), "-p", sc64_lock._park_backend(session.port), "dump", "0x00000000", hex(size), str(output)]
    subprocess.run(cmd, check=True, timeout=120)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("rom", type=Path)
    parser.add_argument("--dry-run", action="store_true", help="verify a file; never access hardware")
    parser.add_argument("--readback", type=Path, help="saved/mock dump, required with --dry-run")
    parser.add_argument("--readback-output", type=Path, help="new persistent dump path for hardware mode")
    args = parser.parse_args(argv)
    if args.dry_run and (args.readback is None or args.readback_output is not None):
        parser.error("--dry-run requires --readback and excludes --readback-output")
    if not args.dry_run and (args.readback is not None or args.readback_output is None):
        parser.error("hardware mode requires --readback-output and excludes --readback")
    try:
        size, pin, segments = manifest_segments(json.loads(args.manifest.read_text(encoding="utf-8")))
        verify_file(args.rom, size, pin, segments)  # Before any device access.
        if args.dry_run:
            result = verify_file(args.readback, size, pin, segments)
        else:
            # Refuse overwrite before session preflight touches the device.
            if args.readback_output.exists() or args.readback_output.is_symlink():
                raise FileExistsError(args.readback_output)
            with sc64_lock.sc64_session("ROM readback verification", wait_timeout=0, hold_timeout=180) as session:
                dump_cartridge(session, size, args.readback_output)
                result = verify_file(args.readback_output, size, pin, segments)
        print(json.dumps({"passed": True, "mode": "dry-run" if args.dry_run else "hardware", "rom_bytes": size, "rom_sha256": pin, "segments": result}, sort_keys=True))
        return 0
    except (OSError, ValueError, sc64_lock.SC64LockError, sc64_lock.SC64DeviceError, subprocess.SubprocessError) as exc:
        print(f"verification failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
