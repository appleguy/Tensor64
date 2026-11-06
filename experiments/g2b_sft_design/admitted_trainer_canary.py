"""Build a bounded mixed CPU fixture from verified P1 bytes and synthetic chat.

This is not a production corpus conversion or an admitted-chat canary. The
fixture deliberately remains subject to the trainer's CPU and step limits.
"""
import argparse
import hashlib
import json
from pathlib import Path

from experiments.g2b_sft_design.admitted_cpu_canary import read_role, sha


def build(root, receipt_sha, output):
    receipt_path = root / "receipt.json"
    if sha(receipt_path) != receipt_sha:
        raise ValueError("receipt hash mismatch")
    receipt = json.loads(receipt_path.read_text())
    if receipt.get("status") != "UNCLEAN" or receipt.get("admission_verdict") != "PASS_BOUNDED_ORIGINAL_BYTE_AND_SPLIT_CHECKS":
        raise ValueError("unexpected admission verdict")
    roles = {role: read_role(root, role, receipt, count) for role, count in (("TRAIN", 4), ("DEV", 2))}
    if {row[1] for row in roles["TRAIN"]} & {row[1] for row in roles["DEV"]}:
        raise ValueError("selected TRAIN and DEV overlap")
    output.mkdir(parents=True, exist_ok=False)
    result = {}
    for role, rows in roles.items():
        docs = [{"record_id": doc_id, "role": role, "source_family": "fixture",
                 "text": text} for doc_id, _, text in rows]
        chats = [{"record_id": f"{role}-synthetic-chat-{i}", "role": role,
                  "source_family": "fixture", "accepted_for_training": True,
                  "turns": [["user", f"Synthetic {role} question {i}"], ["assistant", " a" * 20]]}
                 for i in range(16 if role == "TRAIN" else 2)]
        sources = []
        for kind, records in (("general", docs), ("chat", chats)):
            filename = f"{role}-{kind}.jsonl"
            payload = b"".join((json.dumps(row, ensure_ascii=False) + "\n").encode() for row in records)
            (output / filename).write_bytes(payload)
            sources.append({"source_id": f"{role}-{kind}", "path": filename,
                            "sha256": hashlib.sha256(payload).hexdigest(), "kind": kind})
        manifest = {"version": 1, "role": role, "fixture_kind": "admitted_documents_synthetic_chat",
                    "train_source_families": ["fixture"], "sources": sources,
                    "original_receipt_sha256": receipt_sha,
                    "original_manifest_sha256": receipt["output_files"][f"{role}.jsonl"]["sha256"],
                    "selected_original_sha256": [row[1] for row in rows]}
        payload = json.dumps(manifest, sort_keys=True).encode()
        (output / f"{role}.json").write_bytes(payload)
        result[role] = hashlib.sha256(payload).hexdigest()
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--receipt-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(build(args.corpus, args.receipt_sha, args.output), sort_keys=True))


if __name__ == "__main__":
    main()
