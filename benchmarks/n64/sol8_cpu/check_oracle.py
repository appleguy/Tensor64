#!/usr/bin/env python3
"""Compare a SOL8 host oracle against the independent, immutable SOL5 oracle.

HOST correctness gate only. It does not inspect the console or establish
MEASURED-PHYS status. Private prompts and logits are never printed.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path

FIELDS = ("ids", "tokens", "logit_crc32")
CONTRACT = ("blob_sha256", "source_commit", "norm_contract",
            "quant_contract", "softmax_contract", "rope_contract",
            "swiglu_contract")


def compare(reference: dict, candidate: dict) -> list[str]:
    problems = []
    for k in CONTRACT:
        if reference.get(k, "SOL4_FP32") != candidate.get(k, "SOL4_FP32"):
            problems.append(f"contract mismatch: {k}")
    ra, ca = reference.get("results"), candidate.get("results")
    if not isinstance(ra, list) or not isinstance(ca, list) or len(ra) != len(ca) or len(ra) != 5:
        return problems + ["expected five corresponding result records"]
    for i, (a, b) in enumerate(zip(ra, ca)):
        if a.get("name") != b.get("name"):
            problems.append(f"prompt {i}: name mismatch")
        for field in FIELDS:
            av, bv = a.get(field), b.get(field)
            if not isinstance(av, list) or not isinstance(bv, list) or av != bv:
                problems.append(f"prompt {i}: {field} mismatch")
        if len(a.get("ids", [])) != 128 or len(a.get("tokens", [])) != 1 or len(a.get("logit_crc32", [])) != 1:
            problems.append(f"prompt {i}: unexpected reference fixture shape")
    return problems


def check_manifest(candidate_file: Path, data: bytes) -> list[str]:
    manifest = candidate_file.parent / "manifest.json"
    if not manifest.exists():
        return []
    m = json.loads(manifest.read_text())
    checksum = hashlib.sha256(data).hexdigest()
    issues = []
    if m.get("expected_sha256") != checksum:
        issues.append("candidate manifest expected_sha256 mismatch")
    if m.get("source_sha256", {}).get("expected.json") != checksum:
        issues.append("candidate source fingerprint expected.json digest mismatch")
    return issues


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path,
                        help="generated build directory or expected.json")
    a = parser.parse_args()
    p = a.candidate / "expected.json" if a.candidate.is_dir() else a.candidate
    raw = p.read_bytes()
    errors = compare(json.loads(a.reference.read_text()), json.loads(raw))
    errors.extend(check_manifest(p, raw))
    if errors:
        for error in errors:
            print(f"HOST oracle FAIL: {error}")
        return 1
    print("HOST oracle PASS: all 5 prompts, all 128 ids, 5 tokens, "
          "5 logit CRC32s; reference contracts and candidate manifest bound")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
