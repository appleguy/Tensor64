import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
import emit_standard_manifest as emitter  # noqa: E402


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def test_emit_joins_filter_and_decontam_with_source_totals(tmp_path):
    fit_root = tmp_path / "schema5" / "fit"
    fit_manifest = write_jsonl(fit_root / "common_corpus" / "part.jsonl", [
        {"doc_id": "doc-a", "source": "common_corpus", "license": "Public Domain",
         "rights_note": "exact allowlist", "tok_counts": {emitter.TOKENIZER_ID: 10},
         "content_hash": "a" * 64, "url_origin": "cc/a", "shard_offset": "cc/a#row=1"},
        {"doc_id": "doc-b", "source": "arcadertfm_machines", "license": "Public Domain",
         "rights_note": "exact allowlist", "tok_counts": {emitter.TOKENIZER_ID: 20},
         "content_hash": "b" * 64, "url_origin": "cc/b", "shard_offset": "cc/b#row=2"},
        {"doc_id": "doc-d", "source": "common_corpus", "license": "Public Domain",
         "rights_note": "exact allowlist", "tok_counts": {emitter.TOKENIZER_ID: 30},
         "content_hash": "d" * 64, "url_origin": "cc/d", "shard_offset": "cc/d#row=3"},
    ])
    nonfit_manifest = write_jsonl(tmp_path / "schema5" / "nonfit" / "fineweb.jsonl", [
        {"doc_id": "doc-c", "source": "fineweb_edu_dedup", "license": None,
         "tok_counts": {emitter.TOKENIZER_ID: 40}, "content_hash": "c" * 64,
         "url_origin": "web/c", "shard_offset": "web/c#row=4"},
    ])
    manifest_list = tmp_path / "paths.txt"
    manifest_list.write_text(f"{fit_manifest}\n{nonfit_manifest}\n", encoding="utf-8")
    status = write_jsonl(tmp_path / "status.jsonl", [
        {"doc_id": "doc-a", "dedup_cluster": "xa", "keep": True, "quality_score": 0.9},
        {"doc_id": "doc-b", "dedup_cluster": "xb", "keep": True, "quality_score": 0.8},
        {"doc_id": "doc-d", "dedup_cluster": "xd", "keep": False,
         "drop_reason": "q_short", "quality_score": 0.1},
        {"doc_id": "doc-c", "dedup_cluster": "xc", "keep": True, "quality_score": 0.7},
    ])
    decontam_dir = tmp_path / "decontam"
    decontam_dir.mkdir()
    input_path = str(tmp_path / "decontam-input.jsonl")
    write_jsonl(Path(input_path), [
        {"doc_id": "doc-a", "text": "answer overlap"},
        {"doc_id": "doc-b", "text": "clean text"},
    ])
    (decontam_dir / "part.drops.jsonl").write_text(json.dumps({
        "line": 1, "id": None, "reason": "eval_13gram_exact",
        "eval_labels": ["heldout200:0:answer"], "n_matching_windows": 1,
    }) + "\n", encoding="utf-8")
    (decontam_dir / "part.summary.json").write_text(json.dumps({
        "input": input_path, "lines": 2, "rows_kept": 1, "rows_dropped_overlap": 1,
        "malformed_dropped": 0, "blank_lines_skipped": 0, "no_text_dropped": 0,
        "drops_file": "part.drops.jsonl",
    }), encoding="utf-8")
    materialized = tmp_path / "materialized.json"
    materialized.write_text(json.dumps({
        "fit_rows": 2, "receipts": [{"input": input_path, "rows": 2}],
    }), encoding="utf-8")

    output = tmp_path / "manifest.jsonl"
    summary_path = tmp_path / "summary.json"
    summary = emitter.build(manifest_list, status, fit_root, decontam_dir, materialized,
                            output, summary_path)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    by_id = {row["doc_id"]: row for row in rows}
    assert len(rows) == 4
    assert by_id["doc-a"]["decontam_status"] == "overlap_drop"
    assert by_id["doc-a"]["decontam_hit"]["eval_labels"] == ["heldout200:0:answer"]
    assert by_id["doc-b"]["final_keep"] is True
    assert by_id["doc-b"]["d640_tokens"] == 20
    assert by_id["doc-d"]["decontam_status"] == "not_scanned_pre_filter"
    assert by_id["doc-c"]["decontam_status"] == "not_fit"
    assert by_id["doc-c"]["rights_note"] == "No per-document rights evidence; excluded from fit"
    assert all("text" not in row for row in rows)
    assert summary["final_unique_tokens"] == 20
    assert summary["sources"]["common_corpus"]["quality_dropped_documents"] == 1
    assert summary["sources"]["common_corpus"]["decontam_dropped_documents"] == 1
    assert summary["sources"]["arcadertfm_machines"]["training_tokens_at_6_5b"] == 80
    assert summary["sources"]["arcadertfm_machines"]["epochs_at_6_5b"] == 4.0
    assert summary["training_exposure"]["6_5b"]["retro_share"] == 80 / 6_500_000_000


def test_decontam_requires_all_materialized_inputs(tmp_path):
    materialized = tmp_path / "materialized.json"
    materialized.write_text(json.dumps({"receipts": [], "fit_rows": 0}), encoding="utf-8")
    with pytest.raises(ValueError, match="input mismatch"):
        emitter.decontam_results(tmp_path, materialized)
