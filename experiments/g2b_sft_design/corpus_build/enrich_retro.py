#!/usr/bin/env python3
"""Rebuild approved-schema manifests for the two confirmed CC0 retro sources."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import unicodedata
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from tokenize_parquet import EXPECTED_SHA, TEXT_NORMALIZATION, TOKENIZER

NORMALIZATION_VERSION = TEXT_NORMALIZATION

ID8 = EXPECTED_SHA[:8]
ARCADE_RIGHTS = "CC0 covers this compiled machine database only; linked manuals excluded"
PANDOCS_RIGHTS = "Pan Docs public-domain declaration; frozen export repo has CC0 1.0 license"


def normalized(text: str) -> str:
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def sha256(text: bytes) -> str:
    return hashlib.sha256(text).hexdigest()


def row_doc_id(source: str, shard_offset: str, content_hash: str) -> str:
    seed = f"t64-row-v1\0{source}\0{shard_offset}\0{content_hash}".encode("utf-8")
    return sha256(seed)


def _row(old: dict[str, Any], raw: str, text: str, tokens: int, source_record_id: str,
         source_family: str, topic: str, shard_offset: str | None = None) -> dict[str, Any]:
    content_hash = sha256(text.encode("utf-8"))
    row_pointer = shard_offset or old["shard_offset"]
    if old.get("license") != "CC0-1.0" or not str(old.get("rights_note", "")).strip():
        raise ValueError(f"{old.get('doc_id')}: missing per-item CC0 rights")
    return {
        "doc_id": row_doc_id(old["source"], row_pointer, content_hash),
        "source": old["source"], "license": old["license"],
        "url_origin": old.get("url_origin"), "rights_note": old["rights_note"],
        "content_hash": content_hash, "dedup_cluster": None, "quality_score": None,
        "decontam_status": "pending", "shard_offset": row_pointer,
        "source_record_id": source_record_id, "text_normalization": NORMALIZATION_VERSION,
        "split": "train", "source_family": source_family, "topic": topic,
        "tok_counts": {ID8: tokens}, "utf8_bytes": len(text.encode("utf-8")),
        "raw_sha256": sha256(raw.encode("utf-8")), "teacher_scored": False,
    }


def _old_rows(path: Path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def build(arcade_json: Path, arcade_manifest: Path, pandocs_dir: Path,
          pandocs_manifest: Path, output_root: Path, text_store: Path) -> dict[str, Any]:
    if hashlib.sha256(TOKENIZER.read_bytes()).hexdigest() != EXPECTED_SHA:
        raise RuntimeError("frozen D640 tokenizer SHA mismatch")
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    fit_root = output_root / "fit"
    arcade_out = fit_root / "arcadertfm_machines" / "arcadertfm_cc0.jsonl"
    pandocs_out = fit_root / "pan_docs" / "pandocs_cc0.jsonl"
    arcade_out.parent.mkdir(parents=True, exist_ok=True)
    pandocs_out.parent.mkdir(parents=True, exist_ok=True)
    text_store.parent.mkdir(parents=True, exist_ok=True)
    if text_store.exists():
        raise FileExistsError(f"preserve existing retro text store; choose a new path: {text_store}")

    records = json.loads(arcade_json.read_text(encoding="utf-8"))
    old = iter(_old_rows(arcade_manifest))
    arcade_tokens = arcade_rows = arcade_hash_changes = arcade_token_changes = 0
    arcade_manifest_rows: list[dict[str, Any]] = []
    text_records: list[dict[str, Any]] = []
    for i, record in enumerate(records):
        raw = json.dumps(record, ensure_ascii=False, sort_keys=True)
        text = normalized(raw)
        token_count = len(tokenizer.encode(text, add_special_tokens=False).ids)
        prior = next(old, None)
        if prior is None or prior.get("shard_offset", "").endswith(f"#record={i}") is False:
            raise ValueError(f"ArcadeRTFM manifest alignment mismatch at record {i}")
        rid = str(record.get("id") or i)
        offset = f"{text_store.resolve()}#row={len(text_records)}"
        row = _row(prior, raw, text, token_count, rid,
                   "retro_arcade_database", "arcade-hardware", offset)
        arcade_hash_changes += prior.get("content_hash") != row["content_hash"]
        arcade_token_changes += int(prior.get("d640_tokens", -1)) != token_count
        arcade_manifest_rows.append(row)
        text_records.append({"text": text, "source": "arcadertfm_machines", "license": "CC0-1.0",
                             "rights_note": ARCADE_RIGHTS, "url_origin": prior.get("url_origin"),
                             "source_record_id": rid, "source_family": "retro_arcade_database",
                             "topic": "arcade-hardware"})
        arcade_rows += 1
        arcade_tokens += token_count
    if next(old, None) is not None:
        raise ValueError("ArcadeRTFM manifest contains extra rows")

    old = iter(_old_rows(pandocs_manifest))
    pan_rows = pan_tokens = pan_hash_changes = pan_token_changes = 0
    pandocs_manifest_rows: list[dict[str, Any]] = []
    files = sorted(pandocs_dir.glob("*.txt"))
    pandocs_source_hash = hashlib.sha256()
    for path in files:
        raw = path.read_text(encoding="utf-8")
        pandocs_source_hash.update(path.name.encode("utf-8"))
        pandocs_source_hash.update(b"\0")
        pandocs_source_hash.update(raw.encode("utf-8"))
        text = normalized(raw)
        token_count = len(tokenizer.encode(text, add_special_tokens=False).ids)
        prior = next(old, None)
        if prior is None or not prior.get("shard_offset", "").endswith(f"/{path.name}#document"):
            raise ValueError(f"Pan Docs manifest alignment mismatch for {path.name}")
        offset = f"{text_store.resolve()}#row={len(text_records)}"
        row = _row(prior, raw, text, token_count, path.name,
                   "retro_pan_docs", "game-boy-technical-documentation", offset)
        pan_hash_changes += prior.get("content_hash") != row["content_hash"]
        pan_token_changes += int(prior.get("d640_tokens", -1)) != token_count
        pandocs_manifest_rows.append(row)
        text_records.append({"text": text, "source": "pan_docs", "license": "CC0-1.0",
                             "rights_note": PANDOCS_RIGHTS, "url_origin": prior.get("url_origin"),
                             "source_record_id": path.name, "source_family": "retro_pan_docs",
                             "topic": "game-boy-technical-documentation"})
        pan_rows += 1
        pan_tokens += token_count
    if next(old, None) is not None:
        raise ValueError("Pan Docs manifest contains extra rows")
    tmp_store = text_store.with_suffix(text_store.suffix + ".tmp")
    pq.write_table(pa.Table.from_pylist(text_records), tmp_store, compression="zstd")
    os.replace(tmp_store, text_store)
    for path, rows in ((arcade_out, arcade_manifest_rows), (pandocs_out, pandocs_manifest_rows)):
        tmp = path.with_suffix(path.suffix + ".tmp")
        with tmp.open("w", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        os.replace(tmp, path)
    result = {"tokenizer_sha256": EXPECTED_SHA, "arcadertfm_rows": arcade_rows,
              "arcadertfm_tokens": arcade_tokens, "arcadertfm_manifest": str(arcade_out),
              "arcadertfm_source_sha256": sha256(arcade_json.read_bytes()),
              "arcadertfm_hash_changes_vs_prior": arcade_hash_changes,
              "arcadertfm_token_count_changes_vs_prior": arcade_token_changes,
              "pandocs_rows": pan_rows, "pandocs_tokens": pan_tokens,
              "pandocs_hash_changes_vs_prior": pan_hash_changes,
              "pandocs_token_count_changes_vs_prior": pan_token_changes,
              "pandocs_source_sha256_name_text": pandocs_source_hash.hexdigest(),
              "pandocs_manifest": str(pandocs_out),
              "retro_text_store": str(text_store.resolve()),
              "retro_text_store_sha256": sha256(text_store.read_bytes()),
              "retro_text_store_rows": len(text_records),
              "total_rows": arcade_rows + pan_rows, "total_tokens": arcade_tokens + pan_tokens}
    (output_root / "retro.summary.json").write_text(json.dumps(result, sort_keys=True) + "\n")
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arcade-json", type=Path, default=Path("/Volumes/Vault/Tensor64/corpus-build-20261117/retro/arcadertfm_machines.json"))
    ap.add_argument("--arcade-manifest", type=Path, default=Path("/Volumes/NVM/Tensor64-Private/working/corpus-build-20261117/manifests/tokenized/arcadertfm_cc0.jsonl"))
    ap.add_argument("--pandocs-dir", type=Path, default=Path("/Volumes/NVM/Tensor64-Private/working/t64-corpus/cc0_pandocs_full_20261011/cleaned_text"))
    ap.add_argument("--pandocs-manifest", type=Path, default=Path("/Volumes/NVM/Tensor64-Private/working/corpus-build-20261117/manifests/tokenized/pandocs_cc0.jsonl"))
    ap.add_argument("--output-root", type=Path, default=Path("/Volumes/NVM/Tensor64-Private/working/corpus-build-20261117/manifests/schema5"))
    ap.add_argument("--text-store", type=Path, default=Path("/Volumes/Vault/Tensor64/corpus-build-20261117/retro/retro_text.schema5.parquet"))
    args = ap.parse_args()
    print(json.dumps(build(args.arcade_json, args.arcade_manifest, args.pandocs_dir,
                           args.pandocs_manifest, args.output_root, args.text_store), sort_keys=True))


if __name__ == "__main__":
    main()
