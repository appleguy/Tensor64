import hashlib
import json

import pyarrow as pa
import pyarrow.parquet as pq

from enrich_manifest import NORMALIZATION, copy_null_license_nonfit, enrich_one, normalized


def test_enriches_approved_schema_and_routes_verified_cc_rows(tmp_path):
    source = tmp_path / "one.parquet"
    raw = "  A\r\nB  "
    pq.write_table(pa.Table.from_pylist([{
        "text": raw, "language": "English", "language_type": "Written",
        "license": "CC0", "identifier": "record-a", "url": "https://example.invalid/a",
        "metadata": {"topic": "manuals", "split": "train"},
    }]), source)
    text = normalized(raw)
    manifest = tmp_path / "legacy.jsonl"
    legacy = {
        "doc_id": "doc-a", "source": "common_corpus", "license": "CC0",
        "url_origin": "https://example.invalid/a", "rights_note": "row license=CC0; exact allowlist",
        "content_hash": hashlib.sha256(text.encode()).hexdigest(), "d640_tokens": 9,
        "decontam_status": "pending", "shard_offset": f"{source}#row=0",
        "text_normalization": NORMALIZATION,
    }
    manifest.write_text(json.dumps(legacy) + "\n")

    receipt = enrich_one(manifest, tmp_path / "out")

    row = json.loads((tmp_path / "out/fit/common_corpus/legacy.jsonl.jsonl").read_text())
    assert row["tok_counts"] == {"27ac228a": 9}
    assert row["utf8_bytes"] == len(text.encode())
    assert row["raw_sha256"] == hashlib.sha256(raw.encode()).hexdigest()
    assert row["shard_offset"] == f"{source}#row=0"
    assert row["source_record_id"] == "record-a"
    assert row["topic"] == "manuals" and row["split"] == "train"
    assert row["teacher_scored"] is False
    assert receipt["fit_rows"] == 1 and receipt["fit_tokens"] == 9
    assert receipt["nonfit_rows"] == 0


def test_rejects_normalized_hash_mismatch(tmp_path):
    source = tmp_path / "one.parquet"
    pq.write_table(pa.Table.from_pylist([{
        "text": "body", "language": "English", "language_type": "Written", "license": "CC0",
    }]), source)
    manifest = tmp_path / "legacy.jsonl"
    manifest.write_text(json.dumps({
        "doc_id": "doc", "source": "common_corpus", "license": "CC0",
        "content_hash": "0" * 64, "d640_tokens": 1,
        "shard_offset": f"{source}#row=0", "text_normalization": NORMALIZATION,
    }) + "\n")
    import pytest
    with pytest.raises(ValueError, match="content hash mismatch"):
        enrich_one(manifest, tmp_path / "out")


def test_null_license_p2_is_copied_only_to_nonfit(tmp_path):
    manifest = tmp_path / "p2.jsonl"
    row = {
        "doc_id": "p2-a", "source": "current_p2:dclm_edu0", "license": None,
        "rights_note": "unverified legacy source rights", "content_hash": "1" * 64,
        "raw_sha256": "2" * 64, "shard_offset": "/vault/p2.parquet#row=0",
        "utf8_bytes": 3, "tok_counts": {"27ac228a": 11}, "decontam_status": "pending",
    }
    manifest.write_text(json.dumps(row) + "\n")
    result = copy_null_license_nonfit(manifest, tmp_path / "out")
    copied = tmp_path / "out/nonfit/current_p2/p2.jsonl"
    assert json.loads(copied.read_text()) == row
    assert result["rows"] == 1 and result["tok_counts"] == {"27ac228a": 11}


def test_nonnull_license_cannot_enter_p2_nonfit_router(tmp_path):
    manifest = tmp_path / "p2.jsonl"
    row = {
        "doc_id": "p2-a", "source": "current_p2:dclm_edu0", "license": "CC0",
        "rights_note": "note", "content_hash": "1" * 64, "raw_sha256": "2" * 64,
        "shard_offset": "/vault/p2.parquet#row=0", "utf8_bytes": 3,
        "tok_counts": {"27ac228a": 11}, "decontam_status": "pending",
    }
    manifest.write_text(json.dumps(row) + "\n")
    import pytest
    with pytest.raises(ValueError, match="not null-license nonfit"):
        copy_null_license_nonfit(manifest, tmp_path / "out")


def test_identical_manifest_filenames_from_distinct_folders_do_not_collide(tmp_path):
    source = tmp_path / "one.parquet"
    text = "body words here"
    pq.write_table(pa.Table.from_pylist([{
        "text": text, "language": "English", "language_type": "Written", "license": "CC0",
    }]), source)
    root = tmp_path / "input"
    paths = [root / "common_corpus" / folder / "same.jsonl" for folder in ("folder-a", "folder-b")]
    for i, manifest in enumerate(paths):
        manifest.parent.mkdir(parents=True)
        manifest.write_text(json.dumps({
            "doc_id": f"doc-{i}", "source": "common_corpus", "license": "CC0",
            "rights_note": "row license=CC0", "content_hash": hashlib.sha256(text.encode()).hexdigest(),
            "d640_tokens": 3, "shard_offset": f"{source}#row=0",
            "text_normalization": NORMALIZATION,
        }) + "\n")
    from enrich_manifest import enrich_one
    out = tmp_path / "out"
    for manifest in paths:
        enrich_one(manifest, out, root)
    assert (out / "fit/common_corpus/folder-a/same.jsonl.jsonl").is_file()
    assert (out / "fit/common_corpus/folder-b/same.jsonl.jsonl").is_file()


def test_empty_eligible_shard_emits_empty_receipts_and_manifests(tmp_path):
    root = tmp_path / "input"
    manifest = root / "common_corpus" / "common_corpus_8" / "subset_14_5.parquet.jsonl"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("", encoding="utf-8")

    result = enrich_one(manifest, tmp_path / "out", root)

    fit = tmp_path / "out/fit/common_corpus/common_corpus_8/subset_14_5.parquet.jsonl.jsonl"
    nonfit = tmp_path / "out/nonfit/common_corpus/common_corpus_8/subset_14_5.parquet.jsonl.jsonl"
    assert result["source"] == "common_corpus"
    assert result["fit_rows"] == 0 and result["fit_tokens"] == 0
    assert fit.read_text(encoding="utf-8") == ""
    assert nonfit.read_text(encoding="utf-8") == ""
