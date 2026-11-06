"""Transactional disk-backed verification of provisional G2-B JSONL sources.

This checks file integrity, roles and exact TRAIN/DEV overlap only. It is not
an admission, rights or near-duplicate receipt, and is not a trainer entrypoint.
"""
from __future__ import annotations

import hashlib
import json
import os
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile

from experiments.g2b_sft_design.source_manifest import _read_pinned


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _check_sha(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise ValueError("expected a lower-case SHA-256")


def _ingest(connection, path, expected_sha, role):
    path = Path(path).resolve(strict=True)
    manifest = json.loads(_read_pinned(path, expected_sha))
    if not isinstance(manifest, dict) or manifest.get("version") != 1 or manifest.get("role") != role:
        raise ValueError("wrong manifest version or role")
    if manifest.get("phase") not in ({None, "stable", "decay", "sft"} if role == "TRAIN" else {None}):
        raise ValueError("invalid manifest phase")
    sources, families = manifest.get("sources"), manifest.get("train_source_families")
    if not isinstance(sources, list) or not sources:
        raise ValueError("manifest requires sources")
    if (not isinstance(families, list) or not families or
            any(not isinstance(v, str) or not v for v in families) or len(set(families)) != len(families)):
        raise ValueError("manifest requires unique TRAIN source families")
    family_set = set(families)
    mode = 1 if manifest.get("synthetic") is True else 2 if manifest.get("fixture_kind") == "admitted_documents_synthetic_chat" else 0
    connection.execute("INSERT INTO manifests VALUES (?, ?, ?, ?)",
                       (role, expected_sha, manifest.get("phase"), mode))
    record_count = 0
    for source in sources:
        if not isinstance(source, dict) or set(source) != {"source_id", "path", "sha256", "kind"}:
            raise ValueError("invalid source descriptor")
        source_id, relative, kind, sha = source["source_id"], source["path"], source["kind"], source["sha256"]
        if not isinstance(source_id, str) or not source_id or kind not in {"general", "chat"}:
            raise ValueError("invalid source identity or kind")
        if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
            raise ValueError("source path must be relative")
        _check_sha(sha)
        source_path = (path.parent / relative).resolve(strict=True)
        if not source_path.is_relative_to(path.parent):
            raise ValueError("source path escapes manifest directory")
        try:
            connection.execute("INSERT INTO sources VALUES (?, ?, ?, ?)", (role, source_id, sha, kind))
        except sqlite3.IntegrityError as exc:
            raise ValueError("duplicate source identity") from exc
        digest, count = hashlib.sha256(), 0
        with source_path.open("rb") as stream:
            for line in stream:
                digest.update(line)
                record = json.loads(line)
                if not isinstance(record, dict) or "source_id" in record or "kind" in record:
                    raise ValueError("invalid record")
                record_id, family = record.get("record_id"), record.get("source_family")
                if not isinstance(record_id, str) or not record_id:
                    raise ValueError("invalid record identity")
                if record.get("role") != role or not isinstance(family, str) or not family:
                    raise ValueError("wrong record role or missing source family")
                if role == "TRAIN" and family not in family_set:
                    raise ValueError("record is not from a declared TRAIN family")
                if kind == "general":
                    if not isinstance(record.get("text"), str) or not record["text"]:
                        raise ValueError("general record requires text")
                    content = record["text"]
                else:
                    if role == "TRAIN" and record.get("accepted_for_training") is not True:
                        raise ValueError("chat record is not accepted for training")
                    content = record.get("turns")
                    if (not isinstance(content, list) or not content or
                            any(not isinstance(t, list) or len(t) != 2 or
                                not all(isinstance(v, str) for v in t) for t in content)):
                        raise ValueError("chat record requires role/text turns")
                content_sha = hashlib.sha256(json.dumps([kind, content], ensure_ascii=False,
                                                        separators=(",", ":")).encode("utf-8")).digest()
                body = json.dumps({"source_id": source_id, "kind": kind, **record},
                                  ensure_ascii=False, separators=(",", ":"))
                try:
                    connection.execute("INSERT INTO records VALUES (?, ?, ?, ?, ?)",
                                       (role, record_id, source_id, content_sha, body))
                except sqlite3.IntegrityError as exc:
                    raise ValueError("duplicate record identity") from exc
                count += 1
        if not count:
            raise ValueError("source is empty")
        if digest.hexdigest() != sha:
            raise ValueError(f"hash mismatch: {source_path.name}")
        record_count += count
    return record_count


def build_catalog(train_path, train_sha, dev_path, dev_sha, output_path):
    """Atomically publish a new catalog after both inputs and overlap checks pass.

    No existing output is replaced. On failure, the unpublished temporary
    database is removed and no training consumer is given its records.
    """
    _check_sha(train_sha)
    _check_sha(dev_sha)
    output = Path(output_path)
    if not output.parent.is_dir():
        raise ValueError("catalog output directory does not exist")
    fd, temporary_name = tempfile.mkstemp(prefix=".g2b-catalog-", suffix=".sqlite", dir=output.parent)
    os.close(fd)
    temporary = Path(temporary_name)
    try:
        with closing(sqlite3.connect(temporary)) as db:
            db.executescript("""
              CREATE TABLE manifests(role TEXT PRIMARY KEY, sha256 TEXT NOT NULL, phase TEXT, synthetic INTEGER NOT NULL);
              CREATE TABLE sources(role TEXT NOT NULL, source_id TEXT NOT NULL, sha256 TEXT NOT NULL,
                                   kind TEXT NOT NULL, PRIMARY KEY(role,source_id));
              CREATE TABLE records(role TEXT NOT NULL, record_id TEXT NOT NULL, source_id TEXT NOT NULL,
                                   content_sha256 BLOB NOT NULL, body TEXT NOT NULL, PRIMARY KEY(role,record_id));
              CREATE INDEX records_content ON records(role,content_sha256);
              CREATE INDEX sources_sha ON sources(role,sha256);
            """)
            db.execute("BEGIN IMMEDIATE")
            train_count = _ingest(db, train_path, train_sha, "TRAIN")
            dev_count = _ingest(db, dev_path, dev_sha, "DEV")
            for table, field in (("sources", "source_id"), ("sources", "sha256"),
                                 ("records", "record_id"), ("records", "content_sha256")):
                # Table and field names are fixed constants above, never manifest input.
                query = (f"SELECT 1 FROM {table} a JOIN {table} b ON a.{field}=b.{field} "
                         "WHERE a.role='TRAIN' AND b.role='DEV' LIMIT 1")
                if db.execute(query).fetchone():
                    raise ValueError("TRAIN and DEV overlap")
            db.commit()
        # The connection must be closed before hashing and publication.
        digest = _sha256(temporary)
        os.link(temporary, output)  # exclusive publication; fails if output exists
        return {"catalog_sha256": digest, "train_manifest_sha256": train_sha,
                "dev_manifest_sha256": dev_sha, "train_records": train_count,
                "dev_records": dev_count, "admission_verified": False,
                "near_duplicate_reviewed": False}
    finally:
        temporary.unlink(missing_ok=True)


def iter_catalog_records(path, expected_sha, role):
    """Read role-scoped records after checking the exact catalog hash."""
    _check_sha(expected_sha)
    path = Path(path).resolve(strict=True)
    if role not in {"TRAIN", "DEV"} or _sha256(path) != expected_sha:
        raise ValueError("invalid role or catalog hash mismatch")
    connection = sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)
    try:
        for (body,) in connection.execute("SELECT body FROM records WHERE role=? ORDER BY rowid", (role,)):
            yield json.loads(body)
    finally:
        connection.close()


def load_fixture_manifests(train_path, train_sha, dev_path, dev_sha):
    """Verify into an ephemeral catalog, then materialize the CPU fixture API.

    Materialization is bounded to CPU fixtures, including explicitly labelled
    mixed canaries. It does not qualify admission or create a production path.
    """
    with tempfile.TemporaryDirectory(prefix="t55-catalog-fixture-") as directory:
        path = Path(directory) / "sources.sqlite"
        receipt = build_catalog(train_path, train_sha, dev_path, dev_sha, path)
        if _sha256(path) != receipt["catalog_sha256"]:
            raise ValueError("catalog hash mismatch")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
            manifests = {}
            for role in ("TRAIN", "DEV"):
                metadata = db.execute("SELECT sha256,phase,synthetic FROM manifests WHERE role=?", (role,)).fetchone()
                if metadata is None or metadata[2] not in (1, 2):
                    raise ValueError("catalog fixture requires explicitly synthetic TRAIN and DEV or a labelled mixed canary")
                rows = db.execute("SELECT record_id,content_sha256,body FROM records WHERE role=? ORDER BY rowid", (role,))
                records, record_ids, content_hashes = [], set(), set()
                for record_id, content_sha, body in rows:
                    records.append(json.loads(body))
                    record_ids.add(record_id)
                    content_hashes.add(content_sha.hex())
                sources = list(db.execute("SELECT source_id,sha256 FROM sources WHERE role=?", (role,)))
                manifests[role] = {"role": role, "phase": metadata[1], "manifest_sha256": metadata[0],
                                   "records": records, "synthetic": metadata[2] == 1,
                                   "source_ids": {x[0] for x in sources}, "source_hashes": {x[1] for x in sources},
                                   "record_ids": record_ids, "content_hashes": content_hashes}
                if metadata[2] == 2:
                    manifests[role]["fixture_kind"] = "admitted_documents_synthetic_chat"
            if manifests["TRAIN"].get("fixture_kind") != manifests["DEV"].get("fixture_kind"):
                raise ValueError("fixture TRAIN and DEV kinds differ")
            return manifests["TRAIN"], manifests["DEV"]
