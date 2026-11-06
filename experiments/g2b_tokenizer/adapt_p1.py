#!/usr/bin/env python3
"""Materialize the pinned P1 original-byte views, with membership checks."""
import argparse
import hashlib
import json
from pathlib import Path

from train import file_sha

RECEIPT_SHA = "6889757488bd2401f390389a3efab136ff4e4a1859d4c3726b38476024a937e0"


def adapt(root, output):
    receipt_path = root / "receipt.json"
    if file_sha(receipt_path) != RECEIPT_SHA:
        raise ValueError("unexpected P1 receipt")
    receipt = json.loads(receipt_path.read_text())
    output.mkdir(parents=True, exist_ok=False)
    summary = {"status": "UNCLEAN", "admission_receipt_sha256": RECEIPT_SHA, "roles": {}}
    for role in ("TRAIN", "DEV", "EVAL"):
        manifest = root / f"{role}.jsonl"
        data = root / f"{role}.utf8.bin"
        for path in (manifest, data):
            if file_sha(path) != receipt["output_files"][path.name]["sha256"]:
                raise ValueError(f"receipt mismatch: {path.name}")
        count = total = offset = 0
        with manifest.open(encoding="utf-8") as rows, data.open("rb") as source, (output / f"{role}.jsonl").open("x", encoding="utf-8") as dest:
            for line in rows:
                row = json.loads(line)
                span = row["original_utf8"]
                if (row["schema"] != "t64-p1-original-utf8-v2" or row["status"] != "UNCLEAN"
                    or row["split"] != role or row["role"] != role.lower()
                    or row["english_only"] is not True or row["requires_non_english_generation"] is not False
                    or row["rights"]["private_research_only_release_unreviewed"] is not False
                    or row["exclusion"] is not None or Path(span["path"]) != data
                    or span["offset"] != offset or span["length"] != row["byte_len"]):
                    raise ValueError(f"invalid membership or span for {role} row {count + 1}")
                raw = source.read(span["length"])
                if len(raw) != span["length"] or hashlib.sha256(raw).hexdigest() != row["sha256"]:
                    raise ValueError(f"byte mismatch for {role} row {count + 1}")
                text = raw.decode("utf-8", "strict")
                dest.write(json.dumps({"role": role, "text": text, "sha256": row["sha256"]}, ensure_ascii=False) + "\n")
                count += 1
                total += len(raw)
                offset += len(raw)
            if source.read(1):
                raise ValueError(f"unreferenced bytes in {role}")
        expected = receipt["roles"][role]
        if (count, total) != (expected["documents"], expected["original_utf8_bytes"]):
            raise ValueError(f"count mismatch in {role}")
        summary["roles"][role] = {"documents": count, "bytes": total, "view_sha256": file_sha(output / f"{role}.jsonl")}
    (output / "adapter_receipt.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    adapt(args.root, args.output)
