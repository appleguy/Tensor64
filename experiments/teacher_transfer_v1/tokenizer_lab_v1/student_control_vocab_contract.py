#!/usr/bin/env python3
"""Validate a proposed 16K *student-native* byte/merge/control ID partition.

Off-console design contract, not a built N64 tokenizer, not a teacher map.
All control IDs are student-owned and consume existing output-head rows.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import json
from pathlib import Path

STUDENT_WIDTH = 16384
BYTE_BASE_WIDTH = 256

def validate_layout(manifest: Mapping) -> dict:
    """Return bounded aggregate shape or fail on any absent/duplicate ID.

    The selected old EOS0/PAD1 artifact is NOT transformed or reinterpreted.
    A new candidate supplies explicit roles, required role names, and a full
    disjoint partition of special, raw-byte base and ordinary learned IDs.
    """
    if manifest.get("vocab_size") != STUDENT_WIDTH:
        raise ValueError("New student vocab must remain exactly 16,384 IDs")
    if manifest.get("teacher_id_map") is not None or manifest.get("runtime_translator_weights"):
        raise ValueError("No teacher ID maps or tokenizer translator on N64")
    specials = manifest.get("student_special_ids")
    required = manifest.get("required_roles")
    byte_base = manifest.get("byte_base_token_ids")
    learned = manifest.get("learned_token_ids")
    if not isinstance(specials, Mapping) or not specials:
        raise ValueError("Explicit student-owned special ID map required")
    if not isinstance(required, Sequence) or isinstance(required, str) or not required:
        raise ValueError("Explicit selected protocol's required role list")
    if any(not isinstance(k, str) or not k for k in specials):
        raise ValueError("Invalid student-special role")
    if any(not isinstance(k, str) or k not in specials for k in required):
        raise ValueError("Required BOS/EOS/EOT/role token not reserved")
    if any(k.startswith("teacher_") for k in specials):
        raise ValueError("Student ABI cannot import teacher control IDs")
    if not isinstance(byte_base, Sequence) or len(byte_base) != BYTE_BASE_WIDTH:
        raise ValueError("All 256 ByteLevel base tokens required")
    if not isinstance(learned, Sequence) or isinstance(learned, str):
        raise ValueError("Ordinary learned ID sequence required")
    parts = [list(specials.values()), list(byte_base), list(learned)]
    ids = [x for part in parts for x in part]
    if len(ids) != STUDENT_WIDTH:
        raise ValueError("Special IDs must reduce learned-merge budget, never add head rows")
    if any(type(x) is not int or not (0 <= x < STUDENT_WIDTH) for x in ids):
        raise ValueError("Out-of-range or invalid student token ID")
    if len(set(ids)) != STUDENT_WIDTH:
        raise ValueError("Duplicate or missing student IDs among byte/learned/special")
    return {
        "schema": "tensor64-student-native-control-vocab-contract-v1",
        "student_ids": STUDENT_WIDTH,
        "byte_base_ids": BYTE_BASE_WIDTH,
        "reserved_special_ids": len(specials),
        "ordinary_learned_ids": len(learned),
        "explicit_roles": sorted(specials),
        "translation_weights": 0,
        "teacher_runtime_ids": 0,
        "evidence": "ID-space structural partition only; not runtime encoding, training or physical N64",
    }

def load_and_validate(path: Path) -> dict:
    return validate_layout(json.loads(path.read_text(encoding="utf-8")))

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("manifest", type=Path)
    args = p.parse_args()
    print(json.dumps(load_and_validate(args.manifest), sort_keys=True))
