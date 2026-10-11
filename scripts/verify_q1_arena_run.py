#!/usr/bin/env python3
"""Verify a Q1 arena execution against an embedded ROM ID and token golden.

This deliberately refuses stale SRAM captures, including validated-complete
captures that belong to a prior image. It can analyze Ares or physical logs.
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from sc64_capture_status import (
    rom_build_ids_from_bytes,
    rom_build_ids_from_telemetry,
    rom_telemetry_association,
)

SLAB_BYTES = 1_431_040
DEVICE1_BEGIN = 0x80400000
DEVICE1_END = 0x807C0000
TOKEN_RE = re.compile(r"^T64BENCH,TOKEN,step=(\d+),id=(\d+),", re.M)
ARENA_RE = re.compile(r"^T64BENCH,RDRAM_ARENA,([^\n]+)$", re.M)
TRAFFIC_RE = re.compile(r"^T64BENCH,Q1_PI_TRAFFIC,([^\n]+)$", re.M)
ERROR_RE = re.compile(r"^(?:STATUS,[^\n]*,failed[^\n]*|TENSOR64 CPU EXCEPTION[^\n]*)$", re.M)


def _fields(line: str) -> dict[str, str]:
    return dict(part.split("=", 1) for part in line.split(",") if "=" in part)


def token_ids(text: str) -> list[int]:
    pairs = [(int(step), int(token)) for step, token in TOKEN_RE.findall(text)]
    if [step for step, _ in pairs] != list(range(len(pairs))):
        raise ValueError("missing or duplicate generated token steps")
    return [tok for _, tok in pairs]


def validate(rom: bytes, telemetry: str, golden: str | None = None,
             min_tokens: int = 1, require_complete: bool = False) -> dict:
    assoc = rom_telemetry_association(
        True,
        rom_build_ids=rom_build_ids_from_bytes(rom),
        telemetry_build_ids=rom_build_ids_from_telemetry(telemetry),
    )
    if not assoc["verified"]:
        raise ValueError(f"ROM/telemetry identity not verified: {assoc['status']}")
    errors = ERROR_RE.findall(telemetry)
    if errors:
        raise ValueError(f"decoder reported errors: {errors[:3]}")
    blocks = ARENA_RE.findall(telemetry)
    if len(blocks) != 1:
        raise ValueError(f"expected exactly one arena record, got {len(blocks)}")
    vals = _fields(blocks[0])
    used = int(vals["local_used"])
    cap = int(vals["local_capacity"])
    slab0 = int(vals["slab0"], 16)
    slab1 = int(vals["slab1"], 16)
    heap_break = int(vals["heap_break"], 16)
    heap_limit = int(vals["heap_limit"], 16)
    if not (0 < used <= cap <= 512 * 1024):
        raise ValueError("invalid local arena accounting")
    if slab0 != DEVICE1_BEGIN or slab1 != DEVICE1_BEGIN + SLAB_BYTES:
        raise ValueError("Device 1 slabs are not at reserved addresses")
    if int(vals["device1_used"]) != 2 * SLAB_BYTES:
        raise ValueError("streaming slab accounting mismatch")
    if heap_limit != DEVICE1_BEGIN or not (0x80000000 < heap_break < heap_limit):
        raise ValueError("missing hard heap ceiling")
    remaining = (DEVICE1_BEGIN - heap_break) + (DEVICE1_END - (slab1 + SLAB_BYTES))
    if remaining < 4 * 1024 * 1024:
        raise ValueError(f"resident headroom below 4 MiB: {remaining} bytes")
    ids = token_ids(telemetry)
    if len(ids) < min_tokens:
        raise ValueError(f"only {len(ids)} generated tokens, need {min_tokens}")
    if golden is not None:
        expected = token_ids(golden)
        if not expected:
            raise ValueError("golden telemetry had no tokens")
        if ids[:min(len(ids), len(expected))] != expected[:min(len(ids), len(expected))]:
            raise ValueError("token mismatch vs golden telemetry")
    # Ares debug console prints DONE via debugf(), whereas a physical SRAM
    # capture retains the t64_hwtelemetry_logf() DONE,1 record instead.
    completed = ("STATUS,t64_q1_decoder,passed" in telemetry and
                 ("T64BENCH,T64_Q1_DECODER_DONE,1" in telemetry or
                  "T64BENCH,DONE" in telemetry or
                  "T64BENCH,SAVE_DMA_COMPLETE,DONE" in telemetry))
    if require_complete and not completed:
        raise ValueError("full decoder completion not verified")
    traffic = [_fields(x) for x in TRAFFIC_RE.findall(telemetry)]
    for row in traffic:
        if int(row["embedding"]) != 2048 or int(row["matrices"]) != 10 * SLAB_BYTES or int(row["lm_head"]) != 2097152:
            raise ValueError(f"PI byte accounting mismatch at step {row['step']}")
    return {
        "status": "verified",
        "rom_build_id": assoc["rom_build_id"],
        "generated_tokens_verified": len(ids),
        "golden_overlap": min(len(ids), len(token_ids(golden))) if golden else None,
        "remaining_cache_bytes": remaining,
        "remaining_cache_mib": round(remaining / (1024 * 1024), 4),
        "heap_break": vals["heap_break"],
        "heap_limit": vals["heap_limit"],
        "pi_traffic_checkpoints": len(traffic),
        "decoder_completed": completed,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--rom", type=Path, required=True)
    ap.add_argument("--telemetry", type=Path, required=True)
    ap.add_argument("--golden-telemetry", type=Path)
    ap.add_argument("--min-tokens", type=int, default=1)
    ap.add_argument("--require-complete", action="store_true")
    ap.add_argument("--output", type=Path)
    a = ap.parse_args()
    result = validate(a.rom.read_bytes(),
                      a.telemetry.read_text(errors="replace"),
                      a.golden_telemetry.read_text(errors="replace") if a.golden_telemetry else None,
                      a.min_tokens, a.require_complete)
    payload = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if a.output:
        a.output.parent.mkdir(parents=True, exist_ok=True)
        a.output.write_text(payload)
    print(payload, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
