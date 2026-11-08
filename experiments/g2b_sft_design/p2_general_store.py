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


def build_resumable(root, receipt_sha, tokenizer_path, tokenizer_sha, output, stage,
                    *, limit=None, batch_size=512, checkpoint=None):
    """Build in committed batches; retain the stage and publish only after verification.

    The pinned manifest and original spans are rechecked on resume, including the
    already-tokenized prefix. A separate advisory lock excludes another builder.
    """
    _check_sha(receipt_sha)
    _check_sha(tokenizer_sha)
    if (limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1)):
        raise ValueError("limit must be a positive integer")
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    root, tokenizer_path, output, stage = map(Path, (root, tokenizer_path, output, stage))
    if stage.resolve() == output.resolve() or stage.parent.resolve() != output.parent.resolve():
        raise ValueError("stage and output must be distinct files in the same directory")
    if sha(root / "receipt.json") != receipt_sha or sha(tokenizer_path) != tokenizer_sha:
        raise ValueError("receipt or tokenizer hash mismatch")
    receipt = json.loads((root / "receipt.json").read_text())
    if (receipt.get("schema") != "t64-p2-original-utf8-admission-v1"
            or receipt.get("status") != "UNCLEAN" or receipt.get("admission_verdict") != "PASS"
            or receipt.get("tokenizer_sha256") != tokenizer_sha):
        raise ValueError("unexpected P2 receipt binding")
    binding = {"receipt_sha256": receipt_sha, "tokenizer_sha256": tokenizer_sha,
               "manifest_sha256": receipt["output_files"]["TRAIN.jsonl"]["sha256"], "limit": limit}
    lock_path = stage.with_name(stage.name + ".lock")
    with lock_path.open("a+") as lock:
        import fcntl  # writer-only POSIX lock; read-only production consumers also run on Windows
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            raise FileExistsError(output)
        created = False
        try:
            fd = os.open(stage, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            os.close(fd)
            created = True
        except FileExistsError:
            pass
        with closing(sqlite3.connect(stage)) as db:
            if created:
                db.executescript("""
                    CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
                    CREATE TABLE documents(ordinal INTEGER PRIMARY KEY, doc_id TEXT NOT NULL UNIQUE,
                      source TEXT NOT NULL, source_family TEXT NOT NULL, topic TEXT NOT NULL,
                      original_sha256 TEXT NOT NULL, token_count INTEGER NOT NULL, tokens BLOB NOT NULL);
                    CREATE TABLE progress(binding TEXT NOT NULL, documents INTEGER NOT NULL,
                                          content_tokens INTEGER NOT NULL, complete INTEGER NOT NULL);
                """)
                db.execute("INSERT INTO progress VALUES (?,0,0,0)", (json.dumps(binding, sort_keys=True),))
                db.commit()
            progress = db.execute("SELECT binding,documents,content_tokens,complete FROM progress").fetchall()
            if len(progress) != 1 or json.loads(progress[0][0]) != binding:
                raise ValueError("P2 stage binding changed")
            _, count, content_tokens, complete = progress[0]
            actual = db.execute("SELECT count(*),coalesce(sum(token_count-2),0),min(ordinal),max(ordinal) FROM documents").fetchone()
            if (actual[:2] != (count, content_tokens)
                    or (count and (actual[2], actual[3]) != (0, count - 1))):
                raise ValueError("P2 stage progress differs from documents")
            if complete not in (0, 1):
                raise ValueError("invalid P2 stage completion flag")
            committed_count = count
            prefix = db.execute("SELECT ordinal,doc_id,source,source_family,topic,original_sha256,"
                                "token_count,tokens FROM documents ORDER BY ordinal")
            tok = load_tokenizer(tokenizer_path)
            rows = iter_role(root, "TRAIN", receipt, with_metadata=True)
            from itertools import islice
            if limit is not None:
                rows = islice(rows, limit)
            seen = 0
            for ordinal, (row, text) in enumerate(rows):
                seen += 1
                fields = [row.get(k) for k in ("doc_id", "source", "source_family", "topic_class")]
                if any(not isinstance(v, str) or not v for v in fields):
                    raise ValueError("P2 document lacks source identity")
                x, y = document(tok, text)
                tokens = [*x, y[-1]]
                if (not tokens or min(tokens) < 0 or max(tokens) > 65535
                        or row.get("content_tokens") != len(tokens) - 2):
                    raise ValueError("P2 token count or ID mismatch")
                record = (ordinal, *fields, row["sha256"], len(tokens),
                          np.asarray(tokens, dtype="<u2").tobytes())
                if ordinal < committed_count:
                    if prefix.fetchone() != record:
                        raise ValueError("P2 stage committed prefix differs from source")
                    continue
                if complete:
                    raise ValueError("completed P2 stage has fewer documents than source")
                db.execute("INSERT INTO documents VALUES (?,?,?,?,?,?,?,?)", record)
                count += 1
                content_tokens += len(tokens) - 2
                if count % batch_size == 0:
                    db.execute("UPDATE progress SET documents=?,content_tokens=?", (count, content_tokens))
                    db.commit()
                    if checkpoint is not None:
                        checkpoint(count)
            expected = receipt["roles"]["TRAIN"]
            if (seen < committed_count or not count or (limit is not None and count != limit)
                    or (limit is None and (count != expected["documents"]
                        or content_tokens != expected["measured_unique_content_tokens"]))):
                raise ValueError("P2 full-store counts differ from receipt")
            expected_metadata = {"version": 1, "status": "UNCLEAN", "role": "TRAIN",
                        **{k: binding[k] for k in ("receipt_sha256", "tokenizer_sha256", "manifest_sha256")},
                        "documents": count, "content_tokens": content_tokens,
                        "bounded": limit is not None, "production_qualified": False}
            if not complete:
                metadata = expected_metadata
                db.executemany("INSERT INTO metadata VALUES (?,?)",
                               ((k, json.dumps(v, sort_keys=True)) for k, v in metadata.items()))
                db.execute("UPDATE progress SET documents=?,content_tokens=?,complete=1", (count, content_tokens))
                db.commit()
            else:
                metadata = {k: json.loads(v) for k, v in db.execute("SELECT key,value FROM metadata")}
                if metadata != expected_metadata:
                    raise ValueError("completed P2 stage metadata mismatch")
        digest = sha(stage)
        os.link(stage, output)
        return {**metadata, "store_sha256": digest}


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
    parser.add_argument("--stage", type=Path, help="retain a resumable, receipt-bound stage")
    args = parser.parse_args()
    if args.stage:
        result = build_resumable(args.corpus, args.receipt_sha, args.tokenizer, args.tokenizer_sha,
                                 args.output, args.stage, limit=args.limit)
    else:
        result = build(args.corpus, args.receipt_sha, args.tokenizer, args.tokenizer_sha,
                       args.output, limit=args.limit)
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
