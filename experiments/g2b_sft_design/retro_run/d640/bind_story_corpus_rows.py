"""Bind selected corpus-v3 metadata to exact materialized text; CPU-only."""
import argparse
import hashlib
import json
from pathlib import Path
import unicodedata

ALLOWED = {"common_corpus": {"Public Domain", "CC0"},
           "arcadertfm_machines": {"CC0-1.0"}, "pan_docs": {"CC0-1.0"}}
NORMALIZATION = "unicode-nfc-canonical-line-endings-trim-v1"


def sha(data):
    return hashlib.sha256(data).hexdigest()


def normalized(text):
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def index(rows):
    result = {}
    for row in rows:
        key = row["doc_id"]
        if not isinstance(key, str) or not key or key in result:
            raise ValueError("invalid or duplicate document ID")
        result[key] = row
    return result


def bind(metadata, text_rows):
    meta, text = index(metadata), index(text_rows)
    if not meta or meta.keys() != text.keys():
        raise ValueError("selected metadata and text must contain the same document IDs")
    result, seen = [], set()
    for key, row in meta.items():
        if (row["final_keep"] is not True or row["fit_eligible"] is not True
                or [row[k] for k in ("quality_status", "dedup_status", "decontam_status")]
                != ["kept", "kept", "clean"]
                or row["decontam_hit"] is not None):
            raise ValueError("document did not pass the original corpus gates")
        if (row["license"] not in ALLOWED.get(row["source"], set())
                or not all(isinstance(row[k], str) and row[k].strip() for k in
                           ("rights_note", "url_origin", "source_record_id", "shard_offset"))
                or row["split"] not in ("train", None)):
            raise ValueError("recorded provenance, split or license is ineligible")
        raw = text[key]["text"]
        if not isinstance(raw, str) or sha(raw.encode()) != row["raw_sha256"]:
            raise ValueError("materialized text disagrees with original raw SHA")
        canonical = normalized(raw)
        digest = sha(canonical.encode())
        if (not canonical or row["text_normalization"] != NORMALIZATION
                or digest != row["content_hash"] or len(canonical.encode()) != row["utf8_bytes"]):
            raise ValueError("normalized text does not match the corpus record")
        if digest in seen:
            raise ValueError("duplicate normalized content")
        seen.add(digest)
        result.append(dict(doc_id=key, record_id=digest, source=row["source"],
                           license=row["license"], rights_note=row["rights_note"],
                           origin=row["url_origin"], source_record_id=row["source_record_id"],
                           raw_sha256=row["raw_sha256"], text=canonical))
    return result


def read(path, expected):
    data = path.read_bytes()
    if sha(data) != expected:
        raise ValueError("selected input file does not match its supplied SHA-256")
    return [json.loads(line) for line in data.splitlines()]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("metadata", "text"):
        p.add_argument(f"--{name}", type=Path, required=True)
        p.add_argument(f"--{name}-sha", required=True)
    a = p.parse_args()
    rows = bind(read(a.metadata, a.metadata_sha), read(a.text, a.text_sha))
    for row in rows:
        print(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
