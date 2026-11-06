"""Read-only, token-by-token provenance audit for a pinned P2 TRAIN store.

The store and the original corpus must remain immutable throughout the audit.
This does not qualify source mix, chat, or a production launch.
"""
import argparse
from contextlib import closing
from itertools import islice
import json
from pathlib import Path
import sqlite3

import numpy as np

from experiments.g2b_sft_design.admitted_cpu_canary import iter_role, sha
from experiments.g2b_sft_design.source_catalog import _check_sha
from experiments.g2b_sft_design.templates import document, load_tokenizer


def audit_store(root, receipt_sha, tokenizer_path, tokenizer_sha, store_path, store_sha):
    """Verify every store row against receipt-bound original bytes and tokenizer."""
    for digest in (receipt_sha, tokenizer_sha, store_sha):
        _check_sha(digest)
    root, tokenizer_path, store_path = map(Path, (root, tokenizer_path, store_path))
    receipt_path = root / "receipt.json"
    if sha(receipt_path) != receipt_sha or sha(tokenizer_path) != tokenizer_sha:
        raise ValueError("receipt or tokenizer hash mismatch")
    if sha(store_path) != store_sha:
        raise ValueError("P2 store hash mismatch")
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get("schema") != "t64-p2-original-utf8-admission-v1"
            or receipt.get("status") != "UNCLEAN" or receipt.get("admission_verdict") != "PASS"
            or receipt.get("tokenizer_sha256") != tokenizer_sha):
        raise ValueError("unexpected P2 receipt binding")
    uri = store_path.resolve(strict=True).as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        metadata = {key: json.loads(value) for key, value in db.execute("SELECT key,value FROM metadata")}
        count = metadata.get("documents")
        bounded = metadata.get("bounded")
        recorded_tokens = metadata.get("content_tokens")
        if (isinstance(count, bool) or not isinstance(count, int) or count < 1
                or not isinstance(bounded, bool) or isinstance(recorded_tokens, bool)
                or not isinstance(recorded_tokens, int) or recorded_tokens < 0):
            raise ValueError("invalid P2 store metadata")
        expected_metadata = {"version": 1, "status": "UNCLEAN", "role": "TRAIN",
                             "receipt_sha256": receipt_sha, "tokenizer_sha256": tokenizer_sha,
                             "manifest_sha256": receipt["output_files"]["TRAIN.jsonl"]["sha256"],
                             "documents": count, "content_tokens": metadata.get("content_tokens"),
                             "bounded": bounded, "production_qualified": False}
        if metadata != expected_metadata:
            raise ValueError("P2 store metadata binding mismatch")
        entries = db.execute("SELECT ordinal,doc_id,source,source_family,topic,original_sha256,"
                             "token_count,tokens FROM documents ORDER BY ordinal")
        rows = iter_role(root, "TRAIN", receipt, with_metadata=True)
        if bounded:
            rows = islice(rows, count)
        tokenizer = load_tokenizer(tokenizer_path)
        seen = content_tokens = 0
        for ordinal, (row, text) in enumerate(rows):
            fields = [row.get(k) for k in ("doc_id", "source", "source_family", "topic_class")]
            if any(not isinstance(value, str) or not value for value in fields):
                raise ValueError("P2 document lacks source identity")
            x, y = document(tokenizer, text)
            tokens = [*x, y[-1]]
            if (not tokens or min(tokens) < 0 or max(tokens) > 65535
                    or row.get("content_tokens") != len(tokens) - 2):
                raise ValueError("P2 token count or ID mismatch")
            expected_row = (ordinal, *fields, row["sha256"], len(tokens),
                            np.asarray(tokens, dtype="<u2").tobytes())
            if entries.fetchone() != expected_row:
                raise ValueError("P2 store row differs from source")
            seen += 1
            content_tokens += len(tokens) - 2
        if seen != count or entries.fetchone() is not None or content_tokens != metadata["content_tokens"]:
            raise ValueError("P2 store counts differ from source")
        expected = receipt["roles"]["TRAIN"]
        if not bounded and (seen != expected["documents"]
                            or content_tokens != expected["measured_unique_content_tokens"]):
            raise ValueError("P2 full-store counts differ from receipt")
    if (sha(store_path) != store_sha or sha(receipt_path) != receipt_sha
            or sha(tokenizer_path) != tokenizer_sha
            or sha(root / "TRAIN.jsonl") != expected_metadata["manifest_sha256"]):
        raise ValueError("P2 audit inputs changed during verification")
    return {"status": "PASS", "role": "TRAIN", "documents": seen,
            "content_tokens": content_tokens, "bounded": bounded,
            "store_sha256": store_sha, "receipt_sha256": receipt_sha,
            "tokenizer_sha256": tokenizer_sha, "manifest_sha256": expected_metadata["manifest_sha256"],
            "production_qualified": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--receipt-sha", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--tokenizer-sha", required=True)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--store-sha", required=True)
    args = parser.parse_args()
    print(json.dumps(audit_store(args.corpus, args.receipt_sha, args.tokenizer,
                                 args.tokenizer_sha, args.store, args.store_sha), sort_keys=True))


if __name__ == "__main__":
    main()
