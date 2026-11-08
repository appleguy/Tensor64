#!/usr/bin/env python3
"""MicroSD Engram Bank Pack & Index Generator for SummerCart64 (T64-Engram-SD).

Builds large-scale (512 MB to 16 GB) non-parametric factual knowledge banks
formatted into 512-byte LBA-aligned sectors for direct deployment to MicroSD.

Features:
  1. Direct LBA Indexing:
     O(1) direct mapping from token n-grams to MicroSD physical sectors.
  2. 16-Bit Fingerprint Verification:
     Per-entry cryptographic/FNV-1a fingerprint to verify key identity and reject
     hash collisions at inference time without pulling full string dictionaries.
  3. Learned Scale Factors:
     FP16 IEEE-754 per-entry scaling factor for symmetric INT8 quantization.
  4. Symmetric 128-Byte and 512-Byte Entry Layouts:
     - 128-byte entry (default): 4 entries per 512-byte LBA sector (4.19M entries in 512 MB).
     - 512-byte entry: 1 wide entry per 512-byte LBA sector (1.05M entries in 512 MB).
  5. Deployment Formats:
     - Raw disk image (.img) with optional MBR partition offset (e.g. LBA 2048 = 1 MiB alignment).
     - Standalone sector bank (.bin) for FAT32 file allocation or direct block writes.
  6. Verification & Inspection:
     Bit-exact validation and single-sector inspection commands.

Usage:
  # Generate a 512 MB synthetic test engram bank (4,194,304 entries)
  python3 codesign/tools/build_sd_engram_bank.py --output engram_bank_512mb.bin --size-mb 512 --synthetic

  # Inspect a specific LBA sector
  python3 codesign/tools/build_sd_engram_bank.py --inspect-lba 1024 --input engram_bank_512mb.bin

  # Verify bank integrity and collision stats
  python3 codesign/tools/build_sd_engram_bank.py --verify --input engram_bank_512mb.bin
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

SECTOR_SIZE = 512
ENTRY_SIZE_128 = 128
ENTRY_SIZE_512 = 512
DEFAULT_START_LBA = 0
PARTITION_START_LBA = 2048  # Standard 1 MiB partition alignment

# Entry 128-byte binary layout:
# uint16_t fingerprint (2B)
# float16  scale_fp16 (2B) ('>e')
# uint32_t token_key (4B)
# uint16_t d_engram (2B)
# uint16_t flags (2B)
# uint32_t reserved (4B)
# int8_t   vector[112] (112B)
# Total = 128 bytes
ENTRY_128_STRUCT = struct.Struct(">H e I HH I 112s")
assert ENTRY_128_STRUCT.size == 128, f"Entry struct size mismatch: {ENTRY_128_STRUCT.size} != 128"

# Sector 512-byte binary layout:
# uint32_t magic ('T6EG' = 0x54364547) (4B)
# uint16_t version (1) (2B)
# uint16_t num_entries (2B)
# uint32_t sector_lba (4B)
# uint16_t fingerprint (2B)
# float16  scale_fp16 (2B) ('>e')
# uint32_t token_key (4B)
# uint16_t d_engram (2B)
# uint16_t flags (2B)
# uint8_t  reserved[8] (8B)
# int8_t   vector[480] (480B)
# Total = 512 bytes
SECTOR_512_STRUCT = struct.Struct(">4s HH I H e I HH 8s 480s")
assert SECTOR_512_STRUCT.size == 512, f"Sector 512 struct size mismatch: {SECTOR_512_STRUCT.size} != 512"

MAGIC_512 = b"T6EG"
VERSION = 1

# Flag definitions
FLAG_VALID = 0x0001
FLAG_ORDER2 = 0x0002
FLAG_ORDER3 = 0x0004
FLAG_FROZEN = 0x0008


def build_mbr_sector(partition_start_lba: int = 2048, partition_sector_count: int = 1048576) -> bytes:
    """Build a standard MBR sector (LBA 0) with a single FAT32 LBA partition."""
    mbr = bytearray(SECTOR_SIZE)
    # Partition entry 1 at offset 446 (0x1BE)
    p_offset = 446
    mbr[p_offset] = 0x80  # Bootable
    mbr[p_offset + 1] = 0x20  # CHS start
    mbr[p_offset + 2] = 0x21
    mbr[p_offset + 3] = 0x00
    mbr[p_offset + 4] = 0x0C  # Partition Type: FAT32 LBA
    mbr[p_offset + 5] = 0xFE  # CHS end
    mbr[p_offset + 6] = 0xFF
    mbr[p_offset + 7] = 0xFF
    # LBA Start (little endian 32-bit)
    struct.pack_into("<I", mbr, p_offset + 8, partition_start_lba)
    # LBA Length (little endian 32-bit)
    struct.pack_into("<I", mbr, p_offset + 12, partition_sector_count)
    # Boot signature at 510..511
    mbr[510] = 0x55
    mbr[511] = 0xAA
    return bytes(mbr)


def validate_mbr_sector(sector: bytes, first_requested: int, last_requested: int) -> Dict[str, Any]:
    """Validate MBR sector according to sd_probe_geometry.h rules."""
    if len(sector) != SECTOR_SIZE:
        raise ValueError(f"Invalid sector size {len(sector)}")
    if sector[510] != 0x55 or sector[511] != 0xAA:
        raise ValueError("Invalid MBR boot signature (missing 0x55 0xAA)")

    for i in range(4):
        p_offset = 446 + 16 * i
        p_type = sector[p_offset + 4]
        if p_type in (0x06, 0x07, 0x0B, 0x0C, 0x0E):
            start = struct.unpack_from("<I", sector, p_offset + 8)[0]
            length = struct.unpack_from("<I", sector, p_offset + 12)[0]
            if start and length:
                end = start + length - 1
                if start <= first_requested and end >= last_requested:
                    return {
                        "layout": 1,
                        "partition_index": i,
                        "partition_type": p_type,
                        "partition_first_lba": start,
                        "partition_last_lba": end,
                        "declared_sectors": length,
                        "valid": True,
                    }
    raise ValueError("No matching valid FAT/MBR partition found spanning requested range")


def float_to_fp16_bytes(val: float) -> bytes:
    """Pack Python float to 2-byte IEEE 754 half-precision float (big-endian)."""
    return np.float16(val).tobytes()


def fp16_bytes_to_float(b: bytes) -> float:
    """Unpack 2-byte IEEE 754 half-precision float."""
    return float(np.frombuffer(b, dtype=">f2")[0] if sys.byteorder == "little" else np.frombuffer(b, dtype="f2")[0])


def fnv1a_32(data: bytes, seed: int = 0x811C9DC5) -> int:
    """Compute 32-bit FNV-1a hash."""
    h = seed & 0xFFFFFFFF
    for b in data:
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


def murmur_hash2_32(key: bytes, seed: int = 0x9747B28C) -> int:
    """Deterministic 32-bit MurmurHash2 implementation."""
    m = 0x5BD1E995
    r = 24
    length = len(key)
    h = (seed ^ length) & 0xFFFFFFFF

    i = 0
    while length >= 4:
        k = key[i] | (key[i + 1] << 8) | (key[i + 2] << 16) | (key[i + 3] << 24)
        k = (k * m) & 0xFFFFFFFF
        k ^= (k >> r)
        k = (k * m) & 0xFFFFFFFF

        h = (h * m) & 0xFFFFFFFF
        h ^= k

        i += 4
        length -= 4

    if length == 3:
        h ^= key[i + 2] << 16
        h ^= key[i + 1] << 8
        h ^= key[i]
        h = (h * m) & 0xFFFFFFFF
    elif length == 2:
        h ^= key[i + 1] << 8
        h ^= key[i]
        h = (h * m) & 0xFFFFFFFF
    elif length == 1:
        h ^= key[i]
        h = (h * m) & 0xFFFFFFFF

    h ^= (h >> 13)
    h = (h * m) & 0xFFFFFFFF
    h ^= (h >> 15)
    return h & 0xFFFFFFFF


DEFAULT_HASH_SEED = 0x9747B28C
DEFAULT_FP_SEED = 0x5436


def calc_token_hash(token_prev: int, token_curr: int, seed: int = DEFAULT_HASH_SEED) -> int:
    """Compute primary hash for a token bigram."""
    key = struct.pack(">HH", token_prev & 0xFFFF, token_curr & 0xFFFF)
    return murmur_hash2_32(key, seed=seed)


def calc_fingerprint(token_prev: int, token_curr: int, seed: int = DEFAULT_FP_SEED) -> int:
    """Compute 16-bit verification fingerprint for collision rejection.

    Uses FNV-1a with a distinct seed so fingerprint is independent of primary index.
    """
    key = struct.pack(">HH", token_prev & 0xFFFF, token_curr & 0xFFFF)
    h = fnv1a_32(key, seed=seed)
    return ((h >> 16) ^ (h & 0xFFFF)) & 0xFFFF


def calc_lba_and_offset(
    token_prev: int,
    token_curr: int,
    total_sectors: int,
    start_lba: int = 0,
    entry_size: int = ENTRY_SIZE_128,
    seed: int = DEFAULT_HASH_SEED,
) -> Tuple[int, int, int]:
    """Calculate LBA sector, entry index within sector, and verification fingerprint.

    Returns:
        (lba, entry_index_in_sector, fingerprint)
    """
    entries_per_sector = SECTOR_SIZE // entry_size
    total_slots = total_sectors * entries_per_sector

    primary_hash = calc_token_hash(token_prev, token_curr, seed=seed)
    slot_index = primary_hash % total_slots

    lba = start_lba + (slot_index // entries_per_sector)
    entry_idx = slot_index % entries_per_sector
    fingerprint = calc_fingerprint(token_prev, token_curr)

    return lba, entry_idx, fingerprint


def pack_entry_128(
    fingerprint: int,
    scale: float,
    token_prev: int,
    token_curr: int,
    vector: Sequence[int],
    d_engram: int = 64,
    flags: int = FLAG_VALID | FLAG_ORDER2,
) -> bytes:
    """Pack single 128-byte engram entry."""
    token_key = ((token_prev & 0xFFFF) << 16) | (token_curr & 0xFFFF)

    # Pad or slice vector to exactly 112 bytes
    vec_bytes = bytearray(112)
    active_len = min(len(vector), 112)
    for i in range(active_len):
        v = int(vector[i])
        vec_bytes[i] = v & 0xFF if v >= 0 else (v + 256) & 0xFF

    return ENTRY_128_STRUCT.pack(
        fingerprint & 0xFFFF,
        float(scale),
        token_key & 0xFFFFFFFF,
        d_engram & 0xFFFF,
        flags & 0xFFFF,
        0,  # reserved
        bytes(vec_bytes),
    )


def unpack_entry_128(raw: bytes) -> Dict[str, Any]:
    """Unpack 128-byte entry into dictionary."""
    if len(raw) != 128:
        raise ValueError(f"Expected 128 bytes, got {len(raw)}")
    fp, scale_val, token_key, d_eng, flags, reserved, vec_raw = ENTRY_128_STRUCT.unpack(raw)

    token_prev = (token_key >> 16) & 0xFFFF
    token_curr = token_key & 0xFFFF

    # Unpack int8 vector
    vec_int8 = np.frombuffer(vec_raw, dtype=np.int8)

    return {
        "fingerprint": fp,
        "scale": float(scale_val),
        "token_key": token_key,
        "token_prev": token_prev,
        "token_curr": token_curr,
        "d_engram": d_eng,
        "flags": flags,
        "is_valid": bool(flags & FLAG_VALID),
        "vector": vec_int8[:d_eng].tolist(),
    }


def pack_sector_512(
    lba: int,
    fingerprint: int,
    scale: float,
    token_prev: int,
    token_curr: int,
    vector: Sequence[int],
    d_engram: int = 256,
    flags: int = FLAG_VALID | FLAG_ORDER2,
) -> bytes:
    """Pack single 512-byte engram sector."""
    token_key = ((token_prev & 0xFFFF) << 16) | (token_curr & 0xFFFF)

    vec_bytes = bytearray(480)
    active_len = min(len(vector), 480)
    for i in range(active_len):
        v = int(vector[i])
        vec_bytes[i] = v & 0xFF if v >= 0 else (v + 256) & 0xFF

    return SECTOR_512_STRUCT.pack(
        MAGIC_512,
        VERSION,
        1,  # num_entries
        lba & 0xFFFFFFFF,
        fingerprint & 0xFFFF,
        float(scale),
        token_key & 0xFFFFFFFF,
        d_engram & 0xFFFF,
        flags & 0xFFFF,
        b"\x00" * 8,  # reserved
        bytes(vec_bytes),
    )


def unpack_sector_512(raw: bytes) -> Dict[str, Any]:
    """Unpack 512-byte engram sector."""
    if len(raw) != 512:
        raise ValueError(f"Expected 512 bytes, got {len(raw)}")
    magic, ver, num_e, lba, fp, scale_val, token_key, d_eng, flags, reserved, vec_raw = SECTOR_512_STRUCT.unpack(raw)

    if magic != MAGIC_512:
        raise ValueError(f"Bad magic: {magic}")

    token_prev = (token_key >> 16) & 0xFFFF
    token_curr = token_key & 0xFFFF
    vec_int8 = np.frombuffer(vec_raw, dtype=np.int8)

    return {
        "magic": magic.decode("latin1", errors="ignore"),
        "version": ver,
        "num_entries": num_e,
        "lba": lba,
        "fingerprint": fp,
        "scale": float(scale_val),
        "token_key": token_key,
        "token_prev": token_prev,
        "token_curr": token_curr,
        "d_engram": d_eng,
        "flags": flags,
        "is_valid": bool(flags & FLAG_VALID),
        "vector": vec_int8[:d_eng].tolist(),
    }


class EngramBankBuilder:
    """Manages creation, population, and serialization of MicroSD engram banks."""

    def __init__(
        self,
        size_mb: int = 512,
        start_lba: int = DEFAULT_START_LBA,
        entry_size: int = ENTRY_SIZE_128,
        d_engram: int = 64,
        seed: int = DEFAULT_HASH_SEED,
        write_mbr: bool = False,
    ):
        self.size_mb = size_mb
        self.total_bytes = size_mb * 1024 * 1024
        self.total_sectors = self.total_bytes // SECTOR_SIZE
        self.start_lba = start_lba
        self.entry_size = entry_size
        self.d_engram = d_engram
        self.seed = seed
        self.write_mbr = write_mbr

        if entry_size not in (ENTRY_SIZE_128, ENTRY_SIZE_512):
            raise ValueError(f"Unsupported entry_size {entry_size}, must be 128 or 512")

        self.entries_per_sector = SECTOR_SIZE // entry_size
        self.total_slots = self.total_sectors * self.entries_per_sector

    def generate_synthetic_bank(
        self,
        output_path: Path,
        num_populated: Optional[int] = None,
        progress_callback=None,
    ) -> Dict[str, Any]:
        """Generate a full synthetic disk image with populated factual slots.

        Populates deterministic synthetic knowledge vectors for stress testing.
        Empty slots remain zeroed.
        """
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)

        if num_populated is None:
            # Default populate ~100k distinct factual associations
            num_populated = min(100_000, self.total_slots)

        print(f"[*] Allocating {self.size_mb} MB bank ({self.total_sectors:,} sectors, {self.total_slots:,} slots)...")
        start_time = time.time()

        # Deterministic generation using PRNG
        rng = np.random.RandomState(42)

        # Hash map of populated slots: slot_idx -> (token_prev, token_curr, scale, vector)
        populated: Dict[int, Tuple[int, int, float, list[int]]] = {}
        collisions = 0

        # Generate synthetic vocab entries
        vocab_size = 8192
        for _ in range(num_populated):
            tp = int(rng.randint(0, vocab_size))
            tc = int(rng.randint(0, vocab_size))
            h = calc_token_hash(tp, tc, seed=self.seed)
            slot = h % self.total_slots

            if slot in populated:
                collisions += 1
                continue

            scale = float(rng.uniform(0.01, 0.5))
            vec = rng.randint(-127, 127, size=self.d_engram).tolist()
            populated[slot] = (tp, tc, scale, vec)

        print(f"[*] Generated {len(populated):,} distinct factual slots (collisions: {collisions}).")

        # Write directly to file in streaming sector chunks
        chunk_sectors = 2048  # 1 MiB write buffer
        chunk_bytes = chunk_sectors * SECTOR_SIZE
        sectors_written = 0
        hasher = hashlib.sha256()

        with open(out_file, "wb") as f:
            # Prepend MBR if requested
            if self.write_mbr and self.start_lba > 0:
                print(f"[*] Writing MBR sector (LBA 0) with partition starting at LBA {self.start_lba}...")
                mbr = build_mbr_sector(self.start_lba, self.total_sectors)
                f.write(mbr)
                hasher.update(mbr)
                pad_sectors = self.start_lba - 1
                if pad_sectors > 0:
                    pad_bytes = bytearray(pad_sectors * SECTOR_SIZE)
                    f.write(pad_bytes)
                    hasher.update(pad_bytes)
            for chunk_start in range(0, self.total_sectors, chunk_sectors):
                chunk_len = min(chunk_sectors, self.total_sectors - chunk_start)
                buffer = bytearray(chunk_len * SECTOR_SIZE)

                for s_offset in range(chunk_len):
                    sec_idx = chunk_start + s_offset
                    lba = self.start_lba + sec_idx

                    if self.entry_size == ENTRY_SIZE_128:
                        for e_idx in range(self.entries_per_sector):
                            slot_idx = sec_idx * self.entries_per_sector + e_idx
                            if slot_idx in populated:
                                tp, tc, sc, vec = populated[slot_idx]
                                fp = calc_fingerprint(tp, tc)
                                entry_bytes = pack_entry_128(
                                    fingerprint=fp,
                                    scale=sc,
                                    token_prev=tp,
                                    token_curr=tc,
                                    vector=vec,
                                    d_engram=self.d_engram,
                                )
                                buf_start = (s_offset * SECTOR_SIZE) + (e_idx * ENTRY_SIZE_128)
                                buffer[buf_start : buf_start + ENTRY_SIZE_128] = entry_bytes
                    else:  # ENTRY_SIZE_512
                        slot_idx = sec_idx
                        if slot_idx in populated:
                            tp, tc, sc, vec = populated[slot_idx]
                            fp = calc_fingerprint(tp, tc)
                            sec_bytes = pack_sector_512(
                                lba=lba,
                                fingerprint=fp,
                                scale=sc,
                                token_prev=tp,
                                token_curr=tc,
                                vector=vec,
                                d_engram=self.d_engram,
                            )
                            buf_start = s_offset * SECTOR_SIZE
                            buffer[buf_start : buf_start + SECTOR_SIZE] = sec_bytes

                f.write(buffer)
                hasher.update(buffer)
                sectors_written += chunk_len

                if progress_callback:
                    progress_callback(sectors_written, self.total_sectors)

        elapsed = time.time() - start_time
        file_sha256 = hasher.hexdigest()
        rate_mb = self.size_mb / max(0.001, elapsed)

        print(f"[+] Bank generated in {elapsed:.2f}s ({rate_mb:.1f} MB/s). SHA256: {file_sha256[:16]}...")

        meta = {
            "file": str(out_file),
            "size_mb": self.size_mb,
            "total_bytes": self.total_bytes,
            "total_sectors": self.total_sectors,
            "total_slots": self.total_slots,
            "populated_slots": len(populated),
            "collision_count": collisions,
            "start_lba": self.start_lba,
            "entry_size": self.entry_size,
            "d_engram": self.d_engram,
            "sha256": file_sha256,
            "sample_keys": [
                {
                    "token_prev": tp,
                    "token_curr": tc,
                    "slot": slot,
                    "lba": self.start_lba + (slot // self.entries_per_sector),
                    "entry_in_sector": slot % self.entries_per_sector,
                    "fingerprint": calc_fingerprint(tp, tc),
                }
                for slot, (tp, tc, _, _) in list(populated.items())[:10]
            ],
        }

        # Save companion JSON
        meta_path = out_file.with_suffix(".json")
        meta_path.write_text(json.dumps(meta, indent=2))
        print(f"[+] Metadata written to {meta_path}")

        return meta


def inspect_lba(image_path: Path, lba: int, start_lba: int = DEFAULT_START_LBA, entry_size: int = ENTRY_SIZE_128):
    """Inspect and print the contents of a specific LBA sector in an engram image."""
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found at {image_path}")

    sec_offset = lba - start_lba
    if sec_offset < 0:
        raise ValueError(f"LBA {lba} is before start_lba {start_lba}")

    byte_offset = sec_offset * SECTOR_SIZE
    file_size = image_path.stat().st_size
    if byte_offset + SECTOR_SIZE > file_size:
        raise ValueError(f"LBA {lba} (offset {byte_offset}) exceeds file size {file_size}")

    with open(image_path, "rb") as f:
        f.seek(byte_offset)
        raw_sector = f.read(SECTOR_SIZE)

    print(f"=== LBA {lba} (Byte Offset: 0x{byte_offset:08X}) ===")
    if entry_size == ENTRY_SIZE_128:
        entries_per_sec = SECTOR_SIZE // ENTRY_SIZE_128
        for i in range(entries_per_sec):
            entry_raw = raw_sector[i * 128 : (i + 1) * 128]
            entry = unpack_entry_128(entry_raw)
            status = "POPULATED" if entry["is_valid"] else "EMPTY"
            print(f"  Slot {i}: [{status}] FP=0x{entry['fingerprint']:04X} "
                  f"Scale={entry['scale']:.6f} "
                  f"Key=({entry['token_prev']}, {entry['token_curr']}) "
                  f"Flags=0x{entry['flags']:04X}")
            if entry["is_valid"]:
                print(f"    Vector[{entry['d_engram']}]: {entry['vector'][:8]}...")
    else:
        sec = unpack_sector_512(raw_sector)
        status = "POPULATED" if sec["is_valid"] else "EMPTY"
        print(f"  Sector: [{status}] Magic='{sec['magic']}' FP=0x{sec['fingerprint']:04X} "
              f"Scale={sec['scale']:.6f} "
              f"Key=({sec['token_prev']}, {sec['token_curr']})")
        if sec["is_valid"]:
            print(f"    Vector[{sec['d_engram']}]: {sec['vector'][:16]}...")


def verify_bank(image_path: Path, meta_path: Optional[Path] = None):
    """Verify bank integrity against companion JSON metadata."""
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found at {image_path}")

    if meta_path is None:
        meta_path = image_path.with_suffix(".json")

    if not meta_path.exists():
        raise FileNotFoundError(f"Metadata not found at {meta_path}")

    meta = json.loads(meta_path.read_text())
    print(f"[*] Verifying bank {image_path} against {meta_path}...")

    # Verify SHA256
    hasher = hashlib.sha256()
    with open(image_path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            hasher.update(chunk)
    actual_sha = hasher.hexdigest()

    if actual_sha != meta["sha256"]:
        raise ValueError(f"SHA256 mismatch! Expected {meta['sha256']}, got {actual_sha}")
    print(f"[+] SHA256 verified: {actual_sha}")

    # Verify sample keys
    start_lba = meta.get("start_lba", 0)
    entry_size = meta.get("entry_size", 128)
    for sample in meta.get("sample_keys", []):
        tp = sample["token_prev"]
        tc = sample["token_curr"]
        lba = sample["lba"]
        e_idx = sample["entry_in_sector"]
        expected_fp = sample["fingerprint"]

        sec_offset = (lba - start_lba) * SECTOR_SIZE
        with open(image_path, "rb") as f:
            f.seek(sec_offset)
            sec_raw = f.read(SECTOR_SIZE)

        if entry_size == 128:
            entry_raw = sec_raw[e_idx * 128 : (e_idx + 1) * 128]
            entry = unpack_entry_128(entry_raw)
            assert entry["fingerprint"] == expected_fp, f"FP mismatch for key ({tp}, {tc})"
            assert entry["token_prev"] == tp, f"Token prev mismatch"
            assert entry["token_curr"] == tc, f"Token curr mismatch"
            assert entry["is_valid"], f"Expected entry to be valid"
        else:
            sec = unpack_sector_512(sec_raw)
            assert sec["fingerprint"] == expected_fp, f"FP mismatch for sector LBA {lba}"
            assert sec["token_prev"] == tp
            assert sec["token_curr"] == tc

    print(f"[+] All {len(meta.get('sample_keys', []))} sample keys successfully verified in-place!")
    print("[+] Bank integrity VERIFIED.")


def main():
    parser = argparse.ArgumentParser(description="MicroSD Engram Bank Builder for Tensor64")
    parser.add_argument("--output", "-o", type=Path, help="Output .bin or .img bank file")
    parser.add_argument("--input", "-i", type=Path, help="Input bank file for inspection/verification")
    parser.add_argument("--size-mb", type=int, default=512, help="Bank size in MB (default: 512)")
    parser.add_argument("--start-lba", type=int, default=DEFAULT_START_LBA, help=f"Starting LBA offset (default: {DEFAULT_START_LBA})")
    parser.add_argument("--entry-size", type=int, default=ENTRY_SIZE_128, choices=[128, 512], help="Entry size in bytes (128 or 512, default: 128)")
    parser.add_argument("--d-engram", type=int, default=64, help="Engram vector dimension (default: 64)")
    parser.add_argument("--mbr", action="store_true", help="Prepend standard MBR partition table at LBA 0")
    parser.add_argument("--synthetic", action="store_true", help="Generate synthetic factual bank")
    parser.add_argument("--inspect-lba", type=int, help="Inspect specific LBA sector")
    parser.add_argument("--verify", action="store_true", help="Verify bank image against metadata")

    parser.add_argument("--sol11-checkpoint", type=Path, help="Model/checkpoint whose SHA binds the SOL11 bank")
    parser.add_argument("--sol11-table", type=Path, action="append", default=[], help="Full contiguous 34-byte rows for one table; repeat eight times")
    parser.add_argument("--sol11-synthetic", action="store_true", help="Make deterministic untrained full tables from the model SHA (proof only)")
    parser.add_argument("--sol11-architecture", type=Path, help="Frozen trainer architecture JSON; packed15 bank (guest compatibility must be verified separately)")
    args = parser.parse_args()

    if args.sol11_checkpoint or args.sol11_table or args.sol11_synthetic or args.sol11_architecture:
        if not args.sol11_checkpoint or not args.output:
            parser.error("SOL11 requires --sol11-checkpoint and --output")
        if args.inspect_lba is not None or args.verify or args.synthetic or args.mbr or (args.sol11_synthetic and args.sol11_table):
            parser.error("SOL11 mode cannot be combined with generic bank or inspection options")
        if __package__:
            from .sol11_sd_bank import build, synthetic_tables, architecture_geometry
        else:
            from sol11_sd_bank import build, synthetic_tables, architecture_geometry
        geometry = architecture_geometry(args.sol11_architecture) if args.sol11_architecture else None
        tables = (synthetic_tables(args.sol11_checkpoint, args.output.with_name(args.output.name + '.tables'), geometry=geometry)
                  if args.sol11_synthetic else args.sol11_table)
        meta = build(args.sol11_checkpoint, tables, args.output, synthetic=args.sol11_synthetic, geometry=geometry)
        print(json.dumps(meta, indent=2))
        return

    if args.inspect_lba is not None:
        if not args.input:
            parser.error("--input is required for --inspect-lba")
        inspect_lba(args.input, args.inspect_lba, start_lba=args.start_lba, entry_size=args.entry_size)
        return

    if args.verify:
        if not args.input:
            parser.error("--input is required for --verify")
        verify_bank(args.input)
        return

    if args.synthetic:
        if not args.output:
            parser.error("--output is required to generate synthetic bank")
        write_mbr = args.mbr or (args.output.suffix.lower() == ".img" and args.start_lba > 0)
        builder = EngramBankBuilder(
            size_mb=args.size_mb,
            start_lba=args.start_lba,
            entry_size=args.entry_size,
            d_engram=args.d_engram,
            write_mbr=write_mbr,
        )
        builder.generate_synthetic_bank(args.output)
        return

    parser.print_help()


if __name__ == "__main__":
    main()
