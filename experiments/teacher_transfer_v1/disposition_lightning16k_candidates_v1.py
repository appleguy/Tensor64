#!/usr/bin/env python3
"""Disposition Q16 Lightning leakage candidates and fingerprint the clean membership.

Raw document hashes, text, scanner snippets, and the HMAC key remain in local
scratch. Durable outputs contain keyed document IDs, public eval IDs, counts,
and hashes only.
"""
from __future__ import annotations

import argparse
import hashlib
import hmac
import json
import stat
from collections import defaultdict
from pathlib import Path

import numpy as np


def hmac_doc(key: bytes, raw_sha: str) -> str:
    return hmac.new(
        key, ("t64-q16-doc-v1:" + raw_sha).encode("ascii"), hashlib.sha256
    ).hexdigest()


def read_jsonl(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def load_flags(flags_dir: Path, key: bytes):
    inputs = [
        *((flags_dir / f"audit_train_0{i}.flags_private.jsonl", "q16_train") for i in range(3)),
        (flags_dir / "audit_selection.flags_private.jsonl", "q16_selection"),
    ]
    candidates = defaultdict(lambda: {"methods": set(), "eval_ids": set(), "eval_sets": set()})
    expected_rows = set()
    for path, corpus in inputs:
        for row in read_jsonl(path):
            raw_sha = row["doc_sha"]
            if len(raw_sha) != 64:
                raise ValueError(f"invalid raw document SHA in {path.name}")
            doc_hmac = hmac_doc(key, raw_sha)
            item = candidates[(corpus, doc_hmac)]
            item["methods"].add(row["method"])
            item["eval_ids"].add(row["eval_id"])
            item["eval_sets"].add(row["eval_set"])
            expected_rows.add((corpus, row["method"], row["eval_set"], doc_hmac, row["eval_id"]))
    return candidates, expected_rows


def validate_candidate_sidecar(path: Path, expected_rows: set):
    observed = set()
    row_count = 0
    for row in read_jsonl(path):
        row_count += 1
        record = (row["corpus"], row["method"], row["eval_set"],
                  row["doc_hmac_sha256"], row["eval_id"])
        if record in observed:
            raise ValueError("duplicate row in candidate sidecar")
        observed.add(record)
    if observed != expected_rows:
        missing = len(expected_rows - observed)
        extra = len(observed - expected_rows)
        raise ValueError(f"candidate sidecar differs from private flags: missing={missing}, extra={extra}")
    return row_count


def load_membership(corpus: str, hash_path: Path, token_path: Path, length_path: Path, key: bytes):
    raw_hashes = [line.strip() for line in hash_path.read_text(encoding="ascii").splitlines() if line.strip()]
    token_counts = np.load(token_path, mmap_mode="r")
    lengths = np.load(length_path, mmap_mode="r")
    if len(raw_hashes) != len(token_counts) or len(raw_hashes) != len(lengths):
        raise ValueError(f"membership arrays do not align for {corpus}")
    if len(set(raw_hashes)) != len(raw_hashes):
        raise ValueError(f"duplicate raw document hashes in {corpus}")
    rows = []
    for raw_sha, token_count, length in zip(raw_hashes, token_counts, lengths):
        token_count = int(token_count)
        length = int(length)
        if length != token_count + 1:
            raise ValueError(f"expected exactly one EOS per {corpus} document")
        rows.append((hmac_doc(key, raw_sha), length))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--key", type=Path, required=True)
    parser.add_argument("--candidate-sidecar", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    mode = stat.S_IMODE(args.key.stat().st_mode)
    if mode != 0o600:
        raise PermissionError(f"HMAC key must have mode 0600; got {mode:04o}")
    key = args.key.read_bytes()
    if len(key) != 32:
        raise ValueError("HMAC key must be exactly 32 bytes")

    export = args.scratch / "train_export"
    candidates, expected_rows = load_flags(args.scratch, key)
    sidecar_rows = validate_candidate_sidecar(args.candidate_sidecar, expected_rows)

    train_rows = load_membership(
        "q16_train", export / "train.doc_hashes_sha256.txt",
        export / "train.doc_token_counts.npy", export / "train.doc_spans.length.npy", key,
    )
    selection_rows = load_membership(
        "q16_selection", export / "selection.doc_hashes_sha256.txt",
        export / "selection.doc_token_counts.npy", export / "selection.doc_spans.length.npy", key,
    )
    memberships = {"q16_train": train_rows, "q16_selection": selection_rows}
    membership_sets = {corpus: {doc_hmac for doc_hmac, _ in rows}
                       for corpus, rows in memberships.items()}

    dispositions = []
    excluded = {corpus: set() for corpus in memberships}
    class_counts = defaultdict(int)
    for (corpus, doc_hmac), candidate in sorted(candidates.items()):
        if doc_hmac not in membership_sets[corpus]:
            raise ValueError(f"candidate HMAC is not in source membership: {corpus}")
        methods = sorted(candidate["methods"])
        if "M1_whole_unit" in methods:
            disposition = "locked-item-text"
            reason = "Exact normalized whole-unit match to pinned locked evaluation text."
        else:
            disposition = "unresolved"
            reason = "Containment-plus-answer candidate has no established harmless-overlap explanation; excluded by default."
        excluded[corpus].add(doc_hmac)
        class_counts[(corpus, disposition)] += 1
        dispositions.append({
            "corpus": corpus,
            "doc_hmac_sha256": doc_hmac,
            "disposition": disposition,
            "reason": reason,
            "methods": methods,
            "eval_sets": sorted(candidate["eval_sets"]),
            "eval_ids": sorted(candidate["eval_ids"]),
        })

    for corpus, rows in memberships.items():
        unknown = excluded[corpus] - membership_sets[corpus]
        if unknown:
            raise ValueError(f"exclusion HMAC missing from membership: {corpus}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dispositions_path = args.output_dir / "lightning16k_q16_candidate_dispositions_v1.jsonl"
    exclusions_path = args.output_dir / "lightning16k_q16_exclusions_hmac_v1.jsonl"
    summary_path = args.output_dir / "lightning16k_q16_clean_membership_summary_v1.json"
    dispositions_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in dispositions), encoding="utf-8"
    )
    exclusion_rows = []
    for row in dispositions:
        exclusion_rows.append({
            "corpus": row["corpus"],
            "doc_hmac_sha256": row["doc_hmac_sha256"],
            "disposition": row["disposition"],
            "reason": row["reason"],
        })
    exclusions_path.write_text(
        "".join(json.dumps(row, sort_keys=True) + "\n" for row in exclusion_rows), encoding="utf-8"
    )

    corpus_summaries = []
    for corpus, rows in memberships.items():
        excluded_hmacs = excluded[corpus]
        before_tokens = sum(length for _, length in rows)
        after_docs = 0
        after_tokens = 0
        clean_digest = hashlib.sha256()
        for doc_hmac, length in rows:
            if doc_hmac in excluded_hmacs:
                continue
            after_docs += 1
            after_tokens += length
            clean_digest.update(f"{corpus}\t{doc_hmac}\t{length}\n".encode("ascii"))
        excluded_tokens = before_tokens - after_tokens
        corpus_summaries.append({
            "corpus": corpus,
            "source_doc_hash_manifest_sha256": hashlib.sha256(
                (export / ("train.doc_hashes_sha256.txt" if corpus == "q16_train" else "selection.doc_hashes_sha256.txt")).read_bytes()
            ).hexdigest(),
            "documents_before": len(rows),
            "tokens_including_eos_before": before_tokens,
            "excluded_documents": len(excluded_hmacs),
            "excluded_tokens_including_eos": excluded_tokens,
            "documents_after": after_docs,
            "tokens_including_eos_after": after_tokens,
            "clean_membership_sha256": clean_digest.hexdigest(),
        })

    summary = {
        "schema": "t64-q16-lightning-candidate-disposition-v1",
        "tokenizer_sha256": "1888c8595d7dc066e7ebc13b15d84f8bac1349ad8d8b6a8ffe38a0df7f1843db",
        "reencode_manifest_sha256": "206db2a19898166b1843d90fbd07b2091a9c46c1212f545dbfc3d83a3b2543f2",
        "candidate_sidecar_sha256": hashlib.sha256(args.candidate_sidecar.read_bytes()).hexdigest(),
        "candidate_sidecar_rows_verified_against_private_flags": sidecar_rows,
        "candidate_documents": len(dispositions),
        "candidate_dispositions": [
            {"corpus": corpus, "disposition": disposition, "documents": count}
            for (corpus, disposition), count in sorted(class_counts.items())
        ],
        "candidate_dispositions_file_sha256": hashlib.sha256(dispositions_path.read_bytes()).hexdigest(),
        "exclusion_list_sha256": hashlib.sha256(exclusions_path.read_bytes()).hexdigest(),
        "membership": corpus_summaries,
        "privacy": "HMAC key, raw document hashes, flags, text, and snippets remain in local scratch; clean membership digests cover ordered corpus/HMAC/token-count rows.",
        "hold": "OPEN; this is candidate disposition evidence, not a clearance or owner-selected screen.",
    }
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
