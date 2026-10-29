#!/usr/bin/env python3
"""Prove item/content disjointness for authorized train/selection/confirmation roles.

Reads only the three named role receipts and aggregate split-integrity metadata.
It never opens the lockbox receipt, lockbox files, or any item text.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


ROLE_RECEIPT_SHA256 = {
    "train": "a0927c91cc72c7d3a636edcf10b8a6ee381cfd591d98db8e25ea42f2a80ddd8a",
    "selection": "df599803330f550124a63375861830755ec31603d443a48626036caf837a3ddd",
    "confirmation": "ffa41bb9977d9719b8159999774c351b957a998361623bd0e8680839e2ba160d",
}
INTEGRITY_SHA256 = "39ff928aaf9d7f5012f8107a56645ba09d6e0ebc10cf3d96dfcd65974bc1adc1"
MATERIALIZATION_SHA256 = "38ed880ebb1c55d3f22ed66205d0caef5a262cbe87d90ec670ec535271d8b4c8"
EXPECTED_COUNTS = {"train": 218_963, "selection": 499, "confirmation": 2_499}
RESIDUALS = [
    "178 train-role and 4 validation-role historical HMAC hits remain unmapped.",
    "297 train-role and 2 selection-role lexical candidates remain excluded by the current sidecar.",
    "No complete semantic, source-family, or all-turn SFT contamination audit is claimed.",
    "The lockbox role was not opened, included, trained on, or scored.",
]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def set_digest(values: set[str]) -> str:
    return hashlib.sha256(("\n".join(sorted(values)) + "\n").encode("ascii")).hexdigest()


def _role_keys(receipt_path: Path, role: str) -> tuple[set[str], set[str]]:
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("role") != role:
        raise ValueError(f"receipt role mismatch: expected {role}")
    if receipt.get("data_integrity_label") != "UNCLEAN / owner-accepted residual risk":
        raise ValueError(f"unexpected integrity label for {role}")
    items = receipt.get("items")
    if not isinstance(items, list) or len(items) != EXPECTED_COUNTS[role]:
        raise ValueError(f"unexpected item count in {role} receipt")
    keys: list[str] = []
    content: list[str] = []
    for item in items:
        key = item.get("item_key_sha256")
        digest = item.get("normalized_sha256")
        if not isinstance(key, str) or len(key) != 64 or not isinstance(digest, str) or len(digest) != 64:
            raise ValueError(f"malformed item digest in {role} receipt")
        keys.append(key)
        content.append(digest)
    if len(set(keys)) != len(keys):
        raise ValueError(f"duplicate item key within {role}")
    return set(keys), set(content)


def build_report(root: Path, created_utc: str | None = None) -> dict[str, Any]:
    materialization_path = root / "materialization.json"
    integrity_path = root / "split_integrity_report_v1.json"
    if sha256_file(materialization_path) != MATERIALIZATION_SHA256:
        raise ValueError("role materialization receipt hash changed")
    if sha256_file(integrity_path) != INTEGRITY_SHA256:
        raise ValueError("split-integrity report hash changed")
    materialization = json.loads(materialization_path.read_text(encoding="utf-8"))
    integrity = json.loads(integrity_path.read_text(encoding="utf-8"))
    roles = ("train", "selection", "confirmation")
    role_sets: dict[str, tuple[set[str], set[str]]] = {}
    receipt_hashes: dict[str, str] = {}
    for role in roles:
        path = root / f"{role}.receipt.json"
        actual = sha256_file(path)
        if actual != ROLE_RECEIPT_SHA256[role]:
            raise ValueError(f"{role} role receipt hash changed")
        if materialization.get("receipt_sha256", {}).get(role) != actual:
            raise ValueError(f"materialization does not bind the {role} receipt")
        if integrity.get("receipt_sha256", {}).get(role) != actual:
            raise ValueError(f"integrity report does not bind the {role} receipt")
        receipt_hashes[role] = actual
        role_sets[role] = _role_keys(path, role)

    pairwise: dict[str, Any] = {}
    for i, left in enumerate(roles):
        for right in roles[i + 1:]:
            left_keys, left_content = role_sets[left]
            right_keys, right_content = role_sets[right]
            pairwise[f"{left}__{right}"] = {
                "item_key_overlap_count": len(left_keys & right_keys),
                "normalized_content_overlap_count": len(left_content & right_content),
            }
    if any(v["item_key_overlap_count"] or v["normalized_content_overlap_count"] for v in pairwise.values()):
        raise ValueError("cross-role item or normalized-content overlap detected")
    return {
        "schema": "tensor64-lfm25-vocab16k-role-disjointness-v1",
        "label": "UNCLEAN",
        "created_utc": created_utc or datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "source": {
            "materialization_sha256": MATERIALIZATION_SHA256,
            "integrity_report_sha256": INTEGRITY_SHA256,
            "role_receipt_sha256": receipt_hashes,
            "method": "Compare opaque item_key_sha256 and normalized_sha256 sets from role receipts; do not read item text.",
        },
        "roles": {
            role: {"count": EXPECTED_COUNTS[role],
                   "normalized_content_unique_count": len(role_sets[role][1]),
                   "item_key_set_sha256": set_digest(role_sets[role][0]),
                   "normalized_content_set_sha256": set_digest(role_sets[role][1])}
            for role in roles
        },
        "pairwise_overlap": pairwise,
        "excluded_roles": {"lockbox": "not opened, not hashed, not used"},
        "residuals": RESIDUALS,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--role-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.output.is_symlink():
        parser.error("output is create-only and already exists")
    report = build_report(args.role_root)
    if not args.output.parent.is_dir() or args.output.parent.is_symlink():
        parser.error("output parent must already exist and may not be a symlink")
    args.output.write_text(json.dumps(report, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"label": report["label"], "roles": report["roles"],
                      "pairwise_overlap": report["pairwise_overlap"],
                      "output_sha256": sha256_file(args.output)}, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
