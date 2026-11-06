"""Stream admitted P2 TRAIN documents into a pinned, disk-backed token store.

This is a replay building block, not a phase-qualified production loader.
No DEV or EVAL records are opened. Inputs must remain immutable while read.
"""
from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
import tempfile

import numpy as np

from experiments.g2b_sft_design.admitted_cpu_canary import iter_role, sha
from experiments.g2b_sft_design.source_catalog import _check_sha
from experiments.g2b_sft_design.templates import document, load_tokenizer


def build(root, receipt_sha, tokenizer_path, tokenizer_sha, output, *, limit=None):
    """Publish a single SQLite file exclusively after all consumed bytes verify."""
    _check_sha(receipt_sha)
    _check_sha(tokenizer_sha)
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer")
    root, tokenizer_path, output = Path(root), Path(tokenizer_path), Path(output)
    receipt_path = root / "receipt.json"
    if sha(receipt_path) != receipt_sha or sha(tokenizer_path) != tokenizer_sha:
        raise ValueError("receipt or tokenizer hash mismatch")
    receipt = json.loads(receipt_path.read_text())
    if (receipt.get("schema") != "t64-p2-original-utf8-admission-v1"
            or receipt.get("status") != "UNCLEAN" or receipt.get("admission_verdict") != "PASS"
            or receipt.get("tokenizer_sha256") != tokenizer_sha):
        raise ValueError("unexpected P2 receipt binding")
    tok = load_tokenizer(tokenizer_path)
    if not output.parent.is_dir():
        raise ValueError("store output directory does not exist")
    fd, name = tempfile.mkstemp(prefix=".g2b-p2-", suffix=".sqlite", dir=output.parent)
    os.close(fd)
    temporary = Path(name)
    count = content_tokens = 0
    try:
        with closing(sqlite3.connect(temporary)) as db:
            db.executescript("""
                CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE documents(ordinal INTEGER PRIMARY KEY, doc_id TEXT NOT NULL UNIQUE,
                  source TEXT NOT NULL, source_family TEXT NOT NULL, topic TEXT NOT NULL,
                  original_sha256 TEXT NOT NULL, token_count INTEGER NOT NULL, tokens BLOB NOT NULL);
            """)
            db.execute("BEGIN IMMEDIATE")
            rows = iter_role(root, "TRAIN", receipt, with_metadata=True)
            if limit is not None:
                from itertools import islice
                rows = islice(rows, limit)
            for row, text in rows:
                fields = [row.get(k) for k in ("doc_id", "source", "source_family", "topic_class")]
                if any(not isinstance(v, str) or not v for v in fields):
                    raise ValueError("P2 document lacks source identity")
                x, y = document(tok, text)
                tokens = [*x, y[-1]]
                if (not tokens or min(tokens) < 0 or max(tokens) > 65535
                        or row.get("content_tokens") != len(tokens) - 2):
                    raise ValueError("P2 token count or ID mismatch")
                payload = np.asarray(tokens, dtype="<u2").tobytes()
                db.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?)",
                           (count, *fields, row["sha256"], len(tokens), payload))
                count += 1
                content_tokens += len(tokens) - 2
            if not count or (limit is not None and count != limit):
                raise ValueError("insufficient P2 TRAIN documents")
            expected = receipt["roles"]["TRAIN"]
            if limit is None and (count != expected["documents"]
                                  or content_tokens != expected["measured_unique_content_tokens"]):
                raise ValueError("P2 full-store counts differ from receipt")
            metadata = {"version": 1, "status": "UNCLEAN", "role": "TRAIN",
                        "receipt_sha256": receipt_sha, "tokenizer_sha256": tokenizer_sha,
                        "manifest_sha256": receipt["output_files"]["TRAIN.jsonl"]["sha256"],
                        "documents": count, "content_tokens": content_tokens,
                        "bounded": limit is not None, "production_qualified": False}
            db.executemany("INSERT INTO metadata VALUES (?,?)",
                           ((k, json.dumps(v, sort_keys=True)) for k, v in metadata.items()))
            db.commit()
        digest = sha(temporary)
        os.link(temporary, output)
        return {**metadata, "store_sha256": digest}
    finally:
        temporary.unlink(missing_ok=True)


class P2GeneralStore:
    """Immutable, digest-pinned, random document reads; not a phase sampler."""
    def __init__(self, path, expected_sha):
        _check_sha(expected_sha)
        self.path = Path(path).resolve(strict=True)
        if sha(self.path) != expected_sha:
            raise ValueError("P2 token store hash mismatch")
        self.sha256 = expected_sha
        with closing(self._connect()) as db:
            self.metadata = {k: json.loads(v) for k, v in db.execute("SELECT key,value FROM metadata")}
        if (self.metadata.get("version") != 1 or self.metadata.get("role") != "TRAIN"
                or self.metadata.get("status") != "UNCLEAN"
                or self.metadata.get("production_qualified") is not False):
            raise ValueError("invalid P2 token store metadata")

    def _connect(self):
        return sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)

    def lengths(self):
        with closing(self._connect()) as db:
            values = np.fromiter((row[0] for row in db.execute(
                "SELECT token_count FROM documents ORDER BY ordinal")), dtype=np.int64)
        if len(values) != self.metadata["documents"] or np.any(values < 2):
            raise ValueError("P2 document index differs from metadata")
        return values

    def document(self, ordinal):
        if isinstance(ordinal, bool) or not isinstance(ordinal, int) or ordinal < 0:
            raise ValueError("invalid document ordinal")
        with closing(self._connect()) as db:
            row = db.execute("SELECT doc_id,source,source_family,topic,original_sha256,token_count,tokens "
                             "FROM documents WHERE ordinal=?", (ordinal,)).fetchone()
        if row is None:
            raise IndexError("P2 document ordinal out of range")
        tokens = np.frombuffer(row[6], dtype="<u2")
        if len(tokens) != row[5] or len(tokens) < 2 or tokens[0] != 0 or tokens[-1] != 1:
            raise ValueError("invalid P2 token record")
        return {"doc_id": row[0], "source": row[1], "source_family": row[2], "topic": row[3],
                "original_sha256": row[4], "tokens": tokens}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--receipt-sha", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--tokenizer-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    print(json.dumps(build(args.corpus, args.receipt_sha, args.tokenizer, args.tokenizer_sha,
                           args.output, limit=args.limit), sort_keys=True))


if __name__ == "__main__":
    main()
