#!/usr/bin/env python3
"""Upgrade completed legacy token receipts to the approved provenance schema."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import tempfile
import unicodedata
from pathlib import Path
from typing import Any, Iterator

import pyarrow.parquet as pq

TOKENIZER_ID8 = "27ac228a"
TOKENIZER_SHA256 = "27ac228a3eb01c8935f70d715d4c0550a16afb563325157b7bf3e5742919c611"
TOKENIZER_PATH = Path("/Volumes/NVM/Tensor64-Private/working/d640-8k-frozen/tokenizer.json")
NORMALIZATION = "unicode-nfc-canonical-line-endings-trim-v1"
SCHEMA = ["doc_id", "source", "license", "url_origin", "rights_note", "content_hash",
          "dedup_cluster", "quality_score", "decontam_status", "shard_offset",
          "source_record_id", "text_normalization", "split", "source_family", "topic",
          "tok_counts", "utf8_bytes", "raw_sha256", "teacher_scored"]


def normalized(text: str) -> str:
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n")).strip()


def pick(row: dict[str, Any], *keys: str) -> str | None:
    for key in keys:
        value = row.get(key)
        if isinstance(value, str) and value.strip():
            return value
    return None


def text_from(row: dict[str, Any]) -> str:
    return pick(row, "text", "answer", "content") or ""


def _manifest_rows(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if line.strip():
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{line_no}: manifest row is not an object")
                yield row


def _sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_tokenizer() -> None:
    actual = _sha_file(TOKENIZER_PATH)
    if actual != TOKENIZER_SHA256:
        raise RuntimeError(f"frozen D640 tokenizer SHA mismatch: {actual}")


def enrich_one(manifest: Path, output_dir: Path, input_root: Path | None = None) -> dict[str, Any]:
    verify_tokenizer()
    first = next(_manifest_rows(manifest), None)
    root = input_root.resolve() if input_root else manifest.parent.resolve()
    relative = manifest.resolve().relative_to(root)
    source = first.get("source") if first else (relative.parts[0] if relative.parts else None)
    if not isinstance(source, str) or not source:
        raise ValueError(f"{manifest}: cannot infer source for empty token manifest")
    if first is not None:
        norm = first.get("text_normalization")
        if norm != NORMALIZATION:
            raise ValueError(f"{manifest}: unexpected normalization {norm!r}")
        source_path = str(first.get("shard_offset", "")).rsplit("#row=", 1)[0]
        if not source_path or not Path(source_path).is_file():
            raise ValueError(f"{manifest}: missing parquet source pointer {source_path!r}")
    else:
        source_path = None
    if relative.parts and relative.parts[0] == source:
        relative = Path(*relative.parts[1:])
    if not relative.parts or relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"{manifest}: unsafe manifest-relative path {relative}")
    relative_output = relative.parent / (relative.name + ".jsonl")
    fit_path = output_dir / "fit" / source / relative_output
    nonfit_path = output_dir / "nonfit" / source / relative_output
    fit_path.parent.mkdir(parents=True, exist_ok=True)
    nonfit_path.parent.mkdir(parents=True, exist_ok=True)
    marker_path = Path(str(manifest) + ".done.json")
    marker = json.loads(marker_path.read_text()) if marker_path.is_file() else {}
    manifest_sha = _sha_file(manifest)
    marker_output_sha = marker.get("output_sha256")
    if marker_output_sha and marker_output_sha != manifest_sha:
        raise ValueError(f"{manifest}: completion receipt output SHA mismatch")
    marker_input_sha = marker.get("input_sha256")
    marker_tokenizer_sha = marker.get("tokenizer_sha256")
    if marker_tokenizer_sha and marker_tokenizer_sha != TOKENIZER_SHA256:
        raise ValueError(f"{manifest}: D640 tokenizer SHA mismatch: {marker_tokenizer_sha}")
    checkpoint = output_dir / "receipts" / source / (relative.parent / (relative.name + ".json"))
    if checkpoint.is_file():
        saved = json.loads(checkpoint.read_text())
        if (saved.get("input_sha256") == manifest_sha
                and saved.get("source_sha256") == marker_input_sha
                and fit_path.is_file() and nonfit_path.is_file()
                and saved.get("fit_sha256") == _sha_file(fit_path)
                and saved.get("nonfit_sha256") == _sha_file(nonfit_path)):
            return saved["result"]
    if first is None:
        for target in (fit_path, nonfit_path):
            fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
            os.close(fd)
            os.replace(tmp_name, target)
        result = {"manifest": str(manifest), "source_path": None, "source": source,
                  "rows_scanned": 0, "rows_selected": 0, "fit_rows": 0, "fit_tokens": 0,
                  "nonfit_rows": 0, "nonfit_tokens": 0,
                  "source_sha256": marker_input_sha, "input_sha256": manifest_sha,
                  "tokenizer_sha256": TOKENIZER_SHA256,
                  "source_tokenizer_sha256": marker_tokenizer_sha or TOKENIZER_SHA256,
                  "fit_manifest": str(fit_path), "nonfit_manifest": str(nonfit_path)}
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        saved = {"input_sha256": manifest_sha, "source_sha256": marker_input_sha,
                 "fit_sha256": _sha_file(fit_path), "nonfit_sha256": _sha_file(nonfit_path),
                 "result": result}
        tmp_checkpoint = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
        tmp_checkpoint.write_text(json.dumps(saved, sort_keys=True) + "\n")
        os.replace(tmp_checkpoint, checkpoint)
        return result
    tmp_files: list[tuple[Path, Path]] = []
    outputs: dict[str, Any] = {}
    try:
        for target in (fit_path, nonfit_path):
            fd, tmp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
            os.close(fd)
            tmp = Path(tmp_name)
            tmp_files.append((tmp, target))
            outputs[str(target)] = tmp.open("w", encoding="utf-8")
        fit_out, nonfit_out = (outputs[str(fit_path)], outputs[str(nonfit_path)])
        records = iter(_manifest_rows(manifest))
        pending = next(records, None)
        if pending is None or pending.get("doc_id") != first.get("doc_id"):
            raise ValueError(f"{manifest}: manifest changed while opening")
        pf = pq.ParquetFile(source_path)
        rowno = selected = kept_fit = kept_nonfit = fit_tokens = nonfit_tokens = 0
        for batch in pf.iter_batches(batch_size=2048):
            for row in batch.to_pylist():
                idx = rowno
                rowno += 1
                lic = row.get("license")
                eligible = (source != "common_corpus" or
                            (row.get("language") == "English" and row.get("language_type") == "Written"
                             and lic in ("Public Domain", "CC0")))
                raw = text_from(row)
                text = normalized(raw) if raw else ""
                if not eligible or not text:
                    continue
                selected += 1
                if pending is None:
                    raise ValueError(f"{manifest}: missing token row at source row {idx}")
                pointer = pending.get("shard_offset")
                if pointer != f"{source_path}#row={idx}":
                    raise ValueError(f"{manifest}: row alignment mismatch at {idx}: {pointer!r}")
                if pending.get("source") != source or pending.get("text_normalization") != NORMALIZATION:
                    raise ValueError(f"{manifest}: source/normalization changed at row {idx}")
                content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
                if pending.get("content_hash") != content_hash:
                    raise ValueError(f"{manifest}: normalized content hash mismatch at row {idx}")
                if pending.get("license") not in (lic, None if lic in (None, "", "None") else lic):
                    raise ValueError(f"{manifest}: license mismatch at row {idx}")
                token_count = pending.get("d640_tokens")
                if token_count is None:
                    token_count = (pending.get("tok_counts") or {}).get(TOKENIZER_ID8)
                token_count = int(token_count)
                meta = row.get("metadata") if isinstance(row.get("metadata"), dict) else {}
                license_value = lic if isinstance(lic, str) and lic not in ("", "None") else None
                rights = pending.get("rights_note")
                out = {
                    "doc_id": pending["doc_id"], "source": source, "license": license_value,
                    "url_origin": pending.get("url_origin"), "rights_note": rights,
                    "content_hash": content_hash, "dedup_cluster": pending.get("dedup_cluster"),
                    "quality_score": pending.get("quality_score"),
                    "decontam_status": pending.get("decontam_status") or "pending",
                    "shard_offset": f"{source_path}#row={idx}",
                    "source_record_id": pick(row, "identifier", "id", "doc_id") or str(idx),
                    "text_normalization": NORMALIZATION,
                    "split": pick(row, "split") or pick(meta, "split"),
                    "source_family": pick(row, "source_family") or pick(meta, "source_family"),
                    "topic": pick(row, "topic") or pick(meta, "topic"),
                    "tok_counts": {TOKENIZER_ID8: token_count}, "utf8_bytes": len(text.encode("utf-8")),
                    "raw_sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest(),
                    "teacher_scored": pending.get("teacher_scored", False),
                }
                # Only row-licensed PD/CC0 Common Corpus material is admitted to fit.
                to_fit = (source == "common_corpus" and license_value in ("Public Domain", "CC0")
                          and isinstance(rights, str) and bool(rights.strip()))
                target = fit_out if to_fit else nonfit_out
                target.write(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n")
                if to_fit:
                    kept_fit += 1
                    fit_tokens += token_count
                else:
                    kept_nonfit += 1
                    nonfit_tokens += token_count
                pending = next(records, None)
        if pending is not None:
            raise ValueError(f"{manifest}: {selected} selected rows but manifest has extra rows")
        for f in outputs.values():
            f.flush()
            os.fsync(f.fileno())
            f.close()
        for tmp, target in tmp_files:
            os.replace(tmp, target)
        result = {"manifest": str(manifest), "source_path": source_path, "source": source,
                "rows_scanned": rowno, "rows_selected": selected, "fit_rows": kept_fit,
                "fit_tokens": fit_tokens, "nonfit_rows": kept_nonfit,
                "nonfit_tokens": nonfit_tokens,
                "source_sha256": marker_input_sha or _sha_file(Path(source_path)),
                "input_sha256": manifest_sha, "tokenizer_sha256": TOKENIZER_SHA256,
                "source_tokenizer_sha256": marker_tokenizer_sha or TOKENIZER_SHA256,
                "fit_manifest": str(fit_path),
                "nonfit_manifest": str(nonfit_path)}
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        saved = {"input_sha256": manifest_sha, "source_sha256": result["source_sha256"],
                 "fit_sha256": _sha_file(fit_path), "nonfit_sha256": _sha_file(nonfit_path),
                 "result": result}
        tmp_checkpoint = checkpoint.with_suffix(checkpoint.suffix + ".tmp")
        tmp_checkpoint.write_text(json.dumps(saved, sort_keys=True) + "\n")
        os.replace(tmp_checkpoint, checkpoint)
        return result
    except BaseException:
        for f in outputs.values():
            if not f.closed:
                f.close()
        for tmp, _ in tmp_files:
            tmp.unlink(missing_ok=True)
        raise


def copy_null_license_nonfit(manifest: Path, output_dir: Path) -> dict[str, Any]:
    """Preserve an already schema-complete source outside the rights-cleared fit set."""
    target = output_dir / "nonfit" / "current_p2" / manifest.name
    target.parent.mkdir(parents=True, exist_ok=True)
    required = {"doc_id", "source", "content_hash", "raw_sha256", "shard_offset",
                "utf8_bytes", "tok_counts", "decontam_status"}
    fd, temp_name = tempfile.mkstemp(prefix=target.name + ".", suffix=".tmp", dir=target.parent)
    os.close(fd)
    tmp = Path(temp_name)
    rows = tokens = 0
    digest = hashlib.sha256()
    try:
        with manifest.open("rb") as inp, tmp.open("wb") as out:
            for line_no, line in enumerate(inp, 1):
                row = json.loads(line)
                missing = required.difference(row)
                if missing:
                    raise ValueError(f"{manifest}:{line_no}: missing required fields {sorted(missing)}")
                if row.get("license") is not None or row.get("source") != "current_p2:dclm_edu0":
                    raise ValueError(f"{manifest}:{line_no}: P2 row is not null-license nonfit")
                if not isinstance(row.get("rights_note"), str) or not row["rights_note"].strip():
                    raise ValueError(f"{manifest}:{line_no}: missing rights note")
                counts = row["tok_counts"]
                if not isinstance(counts, dict) or TOKENIZER_ID8 not in counts:
                    raise ValueError(f"{manifest}:{line_no}: missing D640 token count")
                rows += 1
                tokens += int(counts[TOKENIZER_ID8])
                out.write(line)
                digest.update(line)
        os.replace(tmp, target)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return {"input": str(manifest), "output": str(target), "rows": rows,
            "tok_counts": {TOKENIZER_ID8: tokens}, "license": None,
            "input_sha256": _sha_file(manifest), "output_sha256": digest.hexdigest()}


def main() -> None:
    verify_tokenizer()
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-root", type=Path, required=True)
    ap.add_argument("--output-root", type=Path, required=True)
    ap.add_argument("--source", action="append", help="process only this source directory name")
    ap.add_argument("--require-all", action="store_true", help="fail if Common Corpus lacks any of 320 shards")
    ap.add_argument("--copy-null-license-nonfit", type=Path, action="append",
                    help="copy a schema-complete null-license manifest to nonfit/current_p2")
    ap.add_argument("--copy-only", action="store_true", help="do not process shard receipts")
    args = ap.parse_args()
    root = args.input_root
    manifests = []
    for marker in root.rglob("*.jsonl.done.json"):
        path = Path(str(marker)[:-len(".done.json")])
        if path.is_file() and (not args.source or any(s in path.parts for s in args.source)):
            manifests.append(path)
    if not manifests and not args.copy_only:
        raise SystemExit("no completed manifest markers found")
    count = 0
    fit_rows = fit_tokens = nonfit_rows = nonfit_tokens = 0
    outroot = args.output_root
    outroot.mkdir(parents=True, exist_ok=True)
    header = {"schema_version": 5, "fields": SCHEMA, "primary_tokenizer_id8": TOKENIZER_ID8,
              "primary_tokenizer_sha256": TOKENIZER_SHA256, "text_normalization": NORMALIZATION,
              "manifest_kind": "fit_and_nonfit_shard_jsonl", "created_utc": os.popen("date -u +%Y-%m-%dT%H:%MZ").read().strip()}
    (outroot / "header.json").write_text(json.dumps(header, sort_keys=True) + "\n")
    for path in args.copy_null_license_nonfit or []:
        result = copy_null_license_nonfit(path, outroot)
        target = outroot / "nonfit" / "current_p2" / (path.name + ".receipt.json")
        target.write_text(json.dumps(result, sort_keys=True) + "\n")
        print(json.dumps({"copied_nonfit": result["output"], "rows": result["rows"],
                          "tokens": result["tok_counts"][TOKENIZER_ID8]}), flush=True)
    if args.copy_only:
        return
    receipt = outroot / "enrichment.receipts.jsonl"
    with receipt.open("a", encoding="utf-8") as rf:
        for path in sorted(manifests):
            result = enrich_one(path, outroot, root)
            rf.write(json.dumps(result, separators=(",", ":")) + "\n")
            rf.flush()
            count += 1
            fit_rows += result["fit_rows"]
            fit_tokens += result["fit_tokens"]
            nonfit_rows += result["nonfit_rows"]
            nonfit_tokens += result["nonfit_tokens"]
            print(json.dumps({"completed": count, "source": result["source"],
                              "manifest": path.name, "fit_rows": result["fit_rows"],
                              "nonfit_rows": result["nonfit_rows"]}), flush=True)
    cc = sum(1 for p in manifests if "common_corpus" in p.parts)
    if args.require_all and cc != 320:
        raise SystemExit(f"incomplete: {cc}/320 Common Corpus manifests enriched")
    summary = {"manifest_count": count, "common_corpus_manifests": cc,
               "fit_rows": fit_rows, "fit_tokens": fit_tokens,
               "nonfit_rows": nonfit_rows, "nonfit_tokens": nonfit_tokens,
               "tokenizer_id8": TOKENIZER_ID8, "tokenizer_sha256": TOKENIZER_SHA256}
    (outroot / "enrichment.summary.json").write_text(json.dumps(summary, sort_keys=True) + "\n")
    print(json.dumps(summary, sort_keys=True))


if __name__ == "__main__":
    main()
