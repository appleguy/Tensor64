import json
from pathlib import Path

from assemble_final_manifest import assemble


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def test_assemble_join_filters_and_pair_counts(tmp_path: Path) -> None:
    fit_root = tmp_path / "manifests" / "fit"
    fit_root.mkdir(parents=True)
    nonfit = tmp_path / "manifests" / "nonfit"
    nonfit.mkdir()
    fit_path = fit_root / "common.jsonl"
    nonfit_path = nonfit / "pending.jsonl"
    rows = [
        {"doc_id": "a" * 64, "source": "common_corpus", "license": "CC0",
         "rights_note": "cleared", "tok_counts": {"27ac228a": 100},
         "content_hash": "a" * 64, "shard_offset": "/x#row=1"},
        {"doc_id": "b" * 64, "source": "common_corpus", "license": "CC0",
         "rights_note": "cleared", "tok_counts": {"27ac228a": 80},
         "content_hash": "b" * 64, "shard_offset": "/x#row=2"},
        {"doc_id": "d" * 64, "source": "common_corpus", "license": "CC0",
         "rights_note": "cleared", "tok_counts": {"27ac228a": 70},
         "content_hash": "d" * 64, "shard_offset": "/x#row=3"},
    ]
    pending = {"doc_id": "c" * 64, "source": "fineweb_edu_dedup", "license": None,
               "rights_note": "pending", "tok_counts": {"27ac228a": 60}}
    write_jsonl(fit_path, rows)
    write_jsonl(nonfit_path, [pending])
    inputs = tmp_path / "input_paths.txt"
    inputs.write_text(f"{fit_path}\n{nonfit_path}\n", encoding="utf-8")

    exact = [
        {"doc_id": "a" * 64, "dedup_cluster": "x1", "keep": True},
        {"doc_id": "b" * 64, "dedup_cluster": "x1", "keep": True},
        {"doc_id": "d" * 64, "dedup_cluster": "xd", "keep": True},
        {"doc_id": "c" * 64, "dedup_cluster": "xc", "keep": True},
    ]
    cluster_a = "n" + "a" * 12
    near = [
        {"doc_id": "a" * 64, "dedup_cluster": cluster_a, "keep": True},
        {"doc_id": "b" * 64, "dedup_cluster": cluster_a, "keep": False,
         "drop_reason": "near_dup"},
        {"doc_id": "d" * 64, "dedup_cluster": "n" + "d" * 12, "keep": True},
        {"doc_id": "c" * 64, "dedup_cluster": "n" + "c" * 12, "keep": True},
    ]
    quality = [{"doc_id": row["doc_id"], "keep": True, "quality_score": 0.9} for row in exact]
    status = [
        {"doc_id": "a" * 64, "dedup_cluster": cluster_a, "keep": True, "quality_score": 0.9},
        {"doc_id": "b" * 64, "dedup_cluster": cluster_a, "keep": False, "quality_score": 0.9},
        {"doc_id": "d" * 64, "dedup_cluster": "n" + "d" * 12, "keep": True, "quality_score": 0.9},
        {"doc_id": "c" * 64, "dedup_cluster": "n" + "c" * 12, "keep": True, "quality_score": 0.9},
    ]
    exact_path, near_path = tmp_path / "exact.jsonl", tmp_path / "near.jsonl"
    quality_path, status_path = tmp_path / "quality.jsonl", tmp_path / "status.jsonl"
    write_jsonl(exact_path, list(reversed(exact)))
    write_jsonl(near_path, near)
    write_jsonl(quality_path, quality)
    write_jsonl(status_path, status)
    exact_pairs = tmp_path / "exact_pairs.json"
    exact_pairs.write_text(json.dumps({"removed_by_source_pair": {"common_corpus -> fineweb": 2}}))
    quality_log = tmp_path / "quality.log"
    quality_log.write_text("quality: docs=4 kept=4 dropped=0\n  q_short 3\n", encoding="utf-8")
    run_summary = tmp_path / "run.json"
    run_summary.write_text(json.dumps({"manifest_sha256": "abc", "stages": {}}), encoding="utf-8")

    decontam_dir = tmp_path / "decontam"
    decontam_dir.mkdir()
    write_jsonl(decontam_dir / "common.drops.jsonl", [
        {"id": "d" * 64, "reason": "eval_13gram_exact",
         "eval_labels": ["heldout200:1:answer"], "n_matching_windows": 2},
    ])
    decontam_manifest = decontam_dir / "manifest.json"
    decontam_manifest.write_text(json.dumps({"sources": [{"drops_file": "common.drops.jsonl"}]}))
    manifest_out, summary_out = tmp_path / "final.jsonl", tmp_path / "summary.json"
    pairs_out, audit_out = tmp_path / "pairs.json", tmp_path / "audit.jsonl"

    result = assemble(
        inputs, exact_path, near_path, quality_path, status_path, fit_root,
        exact_pairs, quality_log, run_summary, decontam_manifest,
        manifest_out, summary_out, pairs_out, audit_out, [6500000000, 13000000000], 4.0,
    )

    final_rows = [json.loads(line) for line in manifest_out.read_text().splitlines()]
    assert [row["doc_id"] for row in final_rows] == ["a" * 64]
    assert final_rows[0]["decontam_status"] == "clear_exact_13gram"
    assert final_rows[0]["d640_tokens"] == 100
    assert result["totals"]["final_tokens"] == 100
    assert result["per_source"]["common_corpus"]["near_dropped_docs"] == 1
    assert result["per_source"]["common_corpus"]["decontam_dropped_docs"] == 1
    assert result["dedup_removed_by_source_pair"]["near"] == {
        "common_corpus -> common_corpus": 1,
    }
    assert result["decontam"]["answer_side_hit_docs"] == 1
    assert json.loads(audit_out.read_text().splitlines()[0])["answer_side"] is True
    assert json.loads(pairs_out.read_text())["exact_removed_by_source_pair"] == {
        "common_corpus -> fineweb": 2,
    }
