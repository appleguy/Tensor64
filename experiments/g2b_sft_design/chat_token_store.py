"""Build a disk-backed, source-bound chat token store for replay development.

This is not an admission check or a trainer entrypoint. The input catalog is a
provisional T-55 format, not the pending SCO-873 admission manifest format.
"""
from __future__ import annotations

from contextlib import closing
import os
from pathlib import Path
import sqlite3
import struct
import tempfile

from experiments.g2b_sft_design.replay_ledger import ReplayLedger
from experiments.g2b_sft_design.source_catalog import _check_sha, _sha256, iter_catalog_records
from experiments.g2b_sft_design.templates import IGNORE, chat, load_tokenizer


def build_chat_token_store(catalog_path, catalog_sha, tokenizer_path, tokenizer_sha,
                           seq_len, output_path):
    """Publish only after every TRAIN chat record is pinned and audited.

    Records are packed independently and streamed to SQLite. The caller must
    separately establish admission, cross-split near-duplicate clearance and
    phase membership. This store neither samples nor enforces exposure caps.
    """
    _check_sha(catalog_sha)
    _check_sha(tokenizer_sha)
    if isinstance(seq_len, bool) or not isinstance(seq_len, int) or seq_len < 2:
        raise ValueError("invalid sequence length")
    tokenizer_path = Path(tokenizer_path).resolve(strict=True)
    if _sha256(tokenizer_path) != tokenizer_sha:
        raise ValueError("tokenizer hash mismatch")
    tokenizer = load_tokenizer(tokenizer_path)
    output = Path(output_path)
    if not output.parent.is_dir():
        raise ValueError("token store output directory does not exist")
    fd, name = tempfile.mkstemp(prefix=".g2b-chat-", suffix=".sqlite", dir=output.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        with closing(sqlite3.connect(temporary)) as db:
            db.executescript("""
                CREATE TABLE metadata(catalog_sha TEXT NOT NULL, tokenizer_sha TEXT NOT NULL,
                                      seq_len INTEGER NOT NULL, role TEXT NOT NULL);
                CREATE TABLE chat(record_id TEXT PRIMARY KEY, source_id TEXT NOT NULL,
                                  inputs BLOB NOT NULL, labels BLOB NOT NULL,
                                  n_tokens INTEGER NOT NULL, n_labels INTEGER NOT NULL);
            """)
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT INTO metadata VALUES (?, ?, ?, 'TRAIN')",
                       (catalog_sha, tokenizer_sha, seq_len))
            count = labels = 0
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
                db.execute("INSERT INTO chat VALUES (?, ?, ?, ?, ?, ?)",
                           (record["record_id"], record["source_id"],
                            struct.pack(f"<{len(x)}H", *x), struct.pack(f"<{len(y)}h", *y),
                            len(x), n_labels))
                count += 1
                labels += n_labels
            if not count:
                raise ValueError("catalog contains no TRAIN chat records")
            db.commit()
        store_sha = _sha256(temporary)
        os.link(temporary, output)
        return {"store_sha256": store_sha, "catalog_sha256": catalog_sha,
                "tokenizer_sha256": tokenizer_sha, "records": count, "labels": labels,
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
        self.seq_len = self._db.execute("SELECT seq_len FROM metadata WHERE role='TRAIN'").fetchone()[0]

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
