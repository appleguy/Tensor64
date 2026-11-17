#!/usr/bin/env python3
"""D640-tokenize current-mix JSONL source snapshots to Vault text stores + private manifests."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

TOKENIZER = Path("/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json")
EXPECTED_SHA = "27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611"
ID8 = EXPECTED_SHA[:8]
NORMALIZATION = "unicode-nfc-canonical-line-endings-trim-v1"


def normalize(text: str) -> str:
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def tokenize_jsonl(input_path: Path, source: str, parquet_out: Path, manifest_out: Path,
                   batch_size: int = 512) -> dict[str, Any]:
    tokenizer_bytes = TOKENIZER.read_bytes()
    tokenizer_sha = sha256(tokenizer_bytes)
    if tokenizer_sha != EXPECTED_SHA:
        raise RuntimeError(f"frozen D640 tokenizer SHA mismatch: {tokenizer_sha}")
    if not input_path.is_file():
        raise FileNotFoundError(input_path)
    if parquet_out.exists() or manifest_out.exists():
        raise FileExistsError("refusing to overwrite existing candidate outputs")
    parquet_out.parent.mkdir(parents=True, exist_ok=True)
    manifest_out.parent.mkdir(parents=True, exist_ok=True)
    fd, parquet_tmp_name = tempfile.mkstemp(prefix=parquet_out.name + ".", suffix=".tmp", dir=parquet_out.parent)
    os.close(fd)
    fd, manifest_tmp_name = tempfile.mkstemp(prefix=manifest_out.name + ".", suffix=".tmp", dir=manifest_out.parent)
    os.close(fd)
    parquet_tmp, manifest_tmp = Path(parquet_tmp_name), Path(manifest_tmp_name)
    parquet_schema = pa.schema([("doc_id", pa.string()), ("text", pa.string())])
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    writer = pq.ParquetWriter(parquet_tmp, parquet_schema, compression="zstd")
    source_hash = hashlib.sha256()
    rows = tokens = input_lines = 0
    by_tok: dict[str, int] = defaultdict(int)
    batch: list[tuple[int, dict[str, Any], str, str]] = []

    def flush(out) -> None:
        nonlocal rows, tokens, batch
        if not batch:
            return
        texts = [item[3] for item in batch]
        encoded = tokenizer.encode_batch(texts, add_special_tokens=False)
        text_records, manifest_records = [], []
        for (line_no, row, raw, text), encoding in zip(batch, encoded):
            rid = row.get("id") or row.get("doc_id") or str(line_no - 1)
            if not isinstance(rid, str):
                rid = str(rid)
            content_hash = sha256(text.encode("utf-8"))
            raw_sha = sha256(raw.encode("utf-8"))
            doc_id = sha256(f"{source}\0{rid}\0{line_no - 1}\0{content_hash}".encode())
            license_value = row.get("license")
            if not isinstance(license_value, str) or license_value.strip() in ("", "None"):
                license_value = None
            rights = row.get("rights_note")
            if not isinstance(rights, str) or not rights.strip():
                rights = "current-mix source row lacks per-document rights evidence; excluded from fit"
            url = row.get("url") or row.get("origin")
            record = {
                "doc_id": doc_id, "source": source, "license": license_value,
                "url_origin": url, "rights_note": rights, "content_hash": content_hash,
                "dedup_cluster": None, "quality_score": None, "decontam_status": "pending",
                "shard_offset": f"{parquet_out.resolve()}#row={rows}",
                "source_record_id": rid, "text_normalization": NORMALIZATION,
                "split": row.get("split"), "source_family": row.get("source_family") or source,
                "topic": row.get("topic"), "tok_counts": {ID8: len(encoding.ids)},
                "utf8_bytes": len(text.encode("utf-8")), "raw_sha256": raw_sha,
                "teacher_scored": False,
            }
            text_records.append({"doc_id": doc_id, "text": text})
            manifest_records.append(record)
            tokens += len(encoding.ids)
            by_tok[ID8] += len(encoding.ids)
            rows += 1
        writer.write_table(pa.Table.from_pylist(text_records, schema=parquet_schema), row_group_size=batch_size)
        for record in manifest_records:
            out.write(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n")
        batch = []

    try:
        with input_path.open("rb") as src, manifest_tmp.open("w", encoding="utf-8") as out:
            for line_no, line in enumerate(src, 1):
                input_lines = line_no
                source_hash.update(line)
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{input_path}:{line_no}: expected object")
                raw = row.get("text")
                if not isinstance(raw, str):
                    raise ValueError(f"{input_path}:{line_no}: missing string text")
                text = normalize(raw)
                if not text:
                    continue
                batch.append((line_no, row, raw, text))
                if len(batch) >= batch_size:
                    flush(out)
            flush(out)
            out.flush()
            os.fsync(out.fileno())
        writer.close()
        if rows == 0:
            raise ValueError(f"empty JSONL candidate source: {input_path}")
        os.replace(parquet_tmp, parquet_out)
        os.replace(manifest_tmp, manifest_out)
    except BaseException:
        writer.close()
        parquet_tmp.unlink(missing_ok=True)
        manifest_tmp.unlink(missing_ok=True)
        raise
    result = {
        "source": source, "input": str(input_path.resolve()), "input_sha256": source_hash.hexdigest(),
        "input_lines": input_lines, "rows": rows, "tok_counts": dict(by_tok),
        "tokenizer_sha256": tokenizer_sha, "text_normalization": NORMALIZATION,
        "parquet": str(parquet_out.resolve()), "parquet_sha256": _file_sha(parquet_out),
        "manifest": str(manifest_out.resolve()), "manifest_sha256": _file_sha(manifest_out),
    }
    receipt = manifest_out.with_suffix(manifest_out.suffix + ".receipt.json")
    receipt.write_text(json.dumps(result, sort_keys=True) + "\n")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", type=Path, required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--parquet-out", type=Path, required=True)
    ap.add_argument("--manifest-out", type=Path, required=True)
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()
    print(json.dumps(tokenize_jsonl(args.input, args.source, args.parquet_out,
                                    args.manifest_out, args.batch_size), sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
