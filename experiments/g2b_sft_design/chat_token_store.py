"""Build a disk-backed, source-bound chat token store for replay development.

This is not an admission check or a trainer entrypoint. The input catalog is a
provisional T-55 format, not the pending SCO-873 admission manifest format.
"""
from __future__ import annotations

from contextlib import closing, nullcontext
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import struct
import tempfile

from experiments.g2b_sft_design.replay_ledger import ReplayLedger
from experiments.g2b_sft_design.source_catalog import _check_sha, _sha256, iter_catalog_records
from experiments.g2b_sft_design.templates import IGNORE, chat, load_tokenizer


def build_chat_token_store(catalog_path, catalog_sha, tokenizer_path, tokenizer_sha,
                           seq_len, output_path, *, base_store=None):
    """Publish only after every TRAIN chat record is pinned and audited.

    Records are packed independently and streamed to SQLite. The caller must
    separately establish admission, cross-split near-duplicate clearance and
    phase membership. When supplied, base_store is copied to a new immutable
    snapshot; its DEV manifest must match, and existing IDs must have identical
    canonical source records and token content.
    This store neither samples nor enforces exposure caps.
    """
    _check_sha(catalog_sha)
    _check_sha(tokenizer_sha)
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 2:
        raise ValueError("invalid sequence length")
    tokenizer_path = Path(tokenizer_path).resolve(strict=True)
    if _sha256(tokenizer_path) != tokenizer_sha:
        raise ValueError("tokenizer hash mismatch")
    tokenizer = load_tokenizer(tokenizer_path)
    catalog_path = Path(catalog_path).resolve(strict=True)
    if _sha256(catalog_path) != catalog_sha:
        raise ValueError("catalog hash mismatch")
    with closing(sqlite3.connect(catalog_path.as_uri() + "?mode=ro", uri=True)) as catalog:
        dev_row = catalog.execute("SELECT sha256 FROM manifests WHERE role='DEV'").fetchone()
    if dev_row is None:
        raise ValueError("catalog lacks DEV manifest")
    dev_sha = dev_row[0]
    _check_sha(dev_sha)
    if base_store is not None and (not isinstance(base_store, ChatTokenStore)
                                   or base_store.seq_len != seq_len
                                   or base_store.tokenizer_sha != tokenizer_sha
                                   or base_store.dev_sha != dev_sha):
        raise ValueError("base chat store configuration differs")
    output = Path(output_path)
    if not output.parent.is_dir():
        raise ValueError("token store output directory does not exist")
    fd, name = tempfile.mkstemp(prefix=".g2b-chat-", suffix=".sqlite", dir=output.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        with closing(sqlite3.connect(temporary)) as db:
            if base_store is None:
                db.executescript("""
                CREATE TABLE metadata(catalog_sha TEXT NOT NULL, tokenizer_sha TEXT NOT NULL,
                                      seq_len INTEGER NOT NULL, role TEXT NOT NULL, dev_sha256 TEXT NOT NULL);
                CREATE TABLE chat(record_id TEXT PRIMARY KEY, source_id TEXT NOT NULL,
                                  inputs BLOB NOT NULL, labels BLOB NOT NULL,
                                  n_tokens INTEGER NOT NULL, n_labels INTEGER NOT NULL,
                                  record_sha256 BLOB NOT NULL);
            """)
            else:
                base_store._db.backup(db)
            db.execute("BEGIN IMMEDIATE")
            if base_store is None:
                db.execute("INSERT INTO metadata VALUES (?, ?, ?, 'TRAIN', ?)",
                           (catalog_sha, tokenizer_sha, seq_len, dev_sha))
            else:
                db.execute("UPDATE metadata SET catalog_sha=?", (catalog_sha,))
            for record in iter_catalog_records(catalog_path, catalog_sha, "TRAIN"):
                if record["kind"] != "chat":
                    continue
                x, y = chat(tokenizer, record["turns"], max_tokens=seq_len)
                # Keep independent mask and EOS validation, without retaining
                # prior records in the in-memory audit ledger.
                audit = ReplayLedger(catalog_sha)
                audit.bind_phase("stable", catalog_sha)
                audit.consume_chat(phase="stable", record_id=record["record_id"],
                                   source_id=record["source_id"], role=record["role"],
                                   inputs=x, labels=y)
                if any(v < 0 or v > 65535 for v in x) or any(v != IGNORE and not 0 <= v <= 32767 for v in y):
                    raise ValueError("token out of packed 16-bit range")
                n_labels = sum(v != IGNORE for v in y)
                record_sha = hashlib.sha256(json.dumps(record, ensure_ascii=False, sort_keys=True,
                                                       separators=(",", ":")).encode("utf-8")).digest()
                row = (record["record_id"], record["source_id"],
                       struct.pack(f"<{len(x)}H", *x), struct.pack(f"<{len(y)}h", *y),
                       len(x), n_labels, record_sha)
                existing = db.execute("SELECT record_id,source_id,inputs,labels,n_tokens,n_labels,record_sha256 FROM chat WHERE record_id=?",
                                      (record["record_id"],)).fetchone()
                if existing is not None:
                    if existing != row:
                        raise ValueError("chat record identity changed across stores")
                else:
                    db.execute("INSERT INTO chat VALUES (?, ?, ?, ?, ?, ?, ?)", row)
            count, labels = db.execute("SELECT count(*), coalesce(sum(n_labels),0) FROM chat").fetchone()
            if not count:
                raise ValueError("catalog contains no TRAIN chat records")
            db.commit()
        store_sha = _sha256(temporary)
        os.link(temporary, output)
        return {"store_sha256": store_sha, "catalog_sha256": catalog_sha,
                "tokenizer_sha256": tokenizer_sha, "dev_manifest_sha256": dev_sha,
                "records": count, "labels": labels,
                "admission_verified": False}
    finally:
        temporary.unlink(missing_ok=True)


def _unpack(row):
    record_id, source_id, x, y, n, labels = row
    return {"record_id": record_id, "source_id": source_id,
            "inputs": list(struct.unpack(f"<{n}H", x)),
            "labels": list(struct.unpack(f"<{n}h", y)), "n_labels": labels}


class ChatTokenStore:
    """Read a hash-verified store without loading the corpus into memory.

    The caller must keep the file immutable for this reader's lifetime and
    bind sampling state and phase membership separately.
    """
    def __init__(self, path, expected_sha):
        _check_sha(expected_sha)
        path = Path(path).resolve(strict=True)
        if _sha256(path) != expected_sha:
            raise ValueError("token store hash mismatch")
        self._db = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
        self.sha256 = expected_sha
        count, first, last = self._db.execute("SELECT count(*), min(rowid), max(rowid) FROM chat").fetchone()
        if count < 1 or first != 1 or last != count:
            self.close()
            raise ValueError("chat store ordinals are not contiguous")
        self.count = count
        try:
            self.seq_len, self.tokenizer_sha, self.dev_sha = self._db.execute(
                "SELECT seq_len, tokenizer_sha, dev_sha256 FROM metadata WHERE role='TRAIN'").fetchone()
            self._db.execute("SELECT record_sha256 FROM chat LIMIT 1").fetchone()
            _check_sha(self.dev_sha)
        except (sqlite3.Error, TypeError, ValueError) as exc:
            self.close()
            raise ValueError("unsupported chat store schema") from exc

    def extends(self, previous):
        """Compare the entire old ordinal prefix, including IDs and token blobs."""
        if (not isinstance(previous, ChatTokenStore) or self.count < previous.count
                or self.seq_len != previous.seq_len or self.tokenizer_sha != previous.tokenizer_sha
                or self.dev_sha != previous.dev_sha):
            return False
        columns = "record_id,source_id,inputs,labels,n_tokens,n_labels,record_sha256"
        old = previous._db.execute(f"SELECT {columns} FROM chat ORDER BY rowid")
        new = self._db.execute(f"SELECT {columns} FROM chat WHERE rowid<=? ORDER BY rowid", (previous.count,))
        return all(a == b for a, b in zip(old, new))

    def close(self):
        self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def get(self, record_id):
        row = self._db.execute(
            "SELECT record_id,source_id,inputs,labels,n_tokens,n_labels FROM chat WHERE record_id=?",
            (record_id,)).fetchone()
        if row is None:
            raise KeyError(record_id)
        return _unpack(row)

    def get_ordinal(self, ordinal):
        if isinstance(ordinal, bool) or not isinstance(ordinal, int) or not 0 <= ordinal < self.count:
            raise ValueError("invalid chat ordinal")
        row = self._db.execute(
            "SELECT record_id,source_id,inputs,labels,n_tokens,n_labels FROM chat WHERE rowid=?",
            (ordinal + 1,)).fetchone()
        return _unpack(row)

    def __iter__(self):
        for row in self._db.execute(
                "SELECT record_id,source_id,inputs,labels,n_tokens,n_labels FROM chat ORDER BY rowid"):
            yield _unpack(row)


def iter_chat_tokens(path, expected_sha):
    """Stream stored TRAIN chat records after verifying the store hash."""
    with ChatTokenStore(path, expected_sha) as store:
        yield from store


def build_manifest_chat_store(manifest_path, manifest_sha, tokenizer_path, tokenizer_sha,
                              dev_sha, seq_len, output_path, *, base_store=None):
    """Create a compact snapshot directly from a pinned TRAIN source_manifest.

    This is tokenization, not an admission or leakage check. Existing rows are
    append-only across the supplied base snapshot; no EVAL bytes are read.
    """
    from experiments.g2b_sft_design.source_manifest import read_manifest

    for digest in (manifest_sha, tokenizer_sha, dev_sha):
        _check_sha(digest)
    if type(seq_len) is not int or seq_len < 2:
        raise ValueError("invalid sequence length")
    if _sha256(Path(tokenizer_path)) != tokenizer_sha:
        raise ValueError("tokenizer hash mismatch")
    manifest = read_manifest(Path(manifest_path), manifest_sha, "TRAIN")
    if not manifest["records"] or any(row["kind"] != "chat" for row in manifest["records"]):
        raise ValueError("manifest requires TRAIN chat records")
    if base_store is not None and (not isinstance(base_store, ChatTokenStore)
            or base_store.seq_len != seq_len or base_store.tokenizer_sha != tokenizer_sha
            or base_store.dev_sha != dev_sha):
        raise ValueError("base chat store configuration differs")
    tokenizer = load_tokenizer(Path(tokenizer_path))
    output = Path(output_path)
    fd, name = tempfile.mkstemp(prefix=".g2b-chat-", suffix=".sqlite", dir=output.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        with closing(sqlite3.connect(temporary)) as db:
            if base_store is None:
                db.executescript("""
                CREATE TABLE metadata(catalog_sha TEXT NOT NULL, tokenizer_sha TEXT NOT NULL,
                                      seq_len INTEGER NOT NULL, role TEXT NOT NULL, dev_sha256 TEXT NOT NULL);
                CREATE TABLE chat(record_id TEXT PRIMARY KEY, source_id TEXT NOT NULL,
                                  inputs BLOB NOT NULL, labels BLOB NOT NULL,
                                  n_tokens INTEGER NOT NULL, n_labels INTEGER NOT NULL,
                                  record_sha256 BLOB NOT NULL);
                """)
            else:
                base_store._db.backup(db)
            db.execute("BEGIN IMMEDIATE")
            if base_store is None:
                db.execute("INSERT INTO metadata VALUES (?, ?, ?, 'TRAIN', ?)",
                           (manifest_sha, tokenizer_sha, seq_len, dev_sha))
            else:
                db.execute("UPDATE metadata SET catalog_sha=?", (manifest_sha,))
            for record in manifest["records"]:
                x, y = chat(tokenizer, record["turns"], max_tokens=seq_len)
                audit = ReplayLedger(manifest_sha)
                audit.bind_phase("stable", manifest_sha)
                audit.consume_chat(phase="stable", record_id=record["record_id"],
                                   source_id=record["source_id"], role=record["role"], inputs=x, labels=y)
                if any(v < 0 or v > 65535 for v in x) or any(v != IGNORE and not 0 <= v <= 32767 for v in y):
                    raise ValueError("token out of packed 16-bit range")
                digest = hashlib.sha256(json.dumps(record, ensure_ascii=False, sort_keys=True,
                                                   separators=(",", ":")).encode("utf-8")).digest()
                row = (record["record_id"], record["source_id"], struct.pack(f"<{len(x)}H", *x),
                       struct.pack(f"<{len(y)}h", *y), len(x), sum(v != IGNORE for v in y), digest)
                old = db.execute("SELECT record_id,source_id,inputs,labels,n_tokens,n_labels,record_sha256 "
                                 "FROM chat WHERE record_id=?", (record["record_id"],)).fetchone()
                if old is not None and old != row:
                    raise ValueError("chat record identity changed across stores")
                if old is None:
                    db.execute("INSERT INTO chat VALUES (?, ?, ?, ?, ?, ?, ?)", row)
            db.commit()
        digest = _sha256(temporary)
        os.link(temporary, output)
        return {"store_sha256": digest, "manifest_sha256": manifest_sha,
                "tokenizer_sha256": tokenizer_sha, "dev_manifest_sha256": dev_sha,
                "admission_verified": False}
    finally:
        temporary.unlink(missing_ok=True)


def main():
    import argparse
    parser = argparse.ArgumentParser(description="Build an unadmitted compact G2-B TRAIN chat snapshot")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha", required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--tokenizer-sha", required=True)
    parser.add_argument("--dev-sha", required=True, help="original P2 DEV manifest SHA")
    parser.add_argument("--seq-len", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base", type=Path)
    parser.add_argument("--base-sha")
    args = parser.parse_args()
    if bool(args.base) != bool(args.base_sha):
        parser.error("--base and --base-sha are required together")
    with (closing(ChatTokenStore(args.base, args.base_sha)) if args.base else nullcontext(None)) as base:
        result = build_manifest_chat_store(args.manifest, args.manifest_sha, args.tokenizer,
                                           args.tokenizer_sha, args.dev_sha, args.seq_len,
                                           args.output, base_store=base)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
