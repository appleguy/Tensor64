import json

import numpy as np

from g2_receipt_tables_v1 import render_receipt


def _write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def test_g2_receipt_tables_from_small_fixture(tmp_path):
    work = tmp_path / "work"
    root = tmp_path / "root"
    (work / "final").mkdir(parents=True)
    (work / "screened").mkdir()
    root.mkdir()

    _write_json(work / "final" / "dedup_counts.json", {
        "total": 4,
        "exact_dropped": 1,
        "minhash_dropped": 0,
        "kept": 3,
        "files": {
            "fw.jsonl": {"kept": 2, "dropped": 1, "chars": 12},
            "dclm.jsonl": {"kept": 1, "dropped": 0, "chars": 6},
        },
        "timings": {"pass_a_s": 1.25, "total_s": 2.5},
        "scratch_bytes": 1024,
        "unflagged_by_verify": 3,
        "verify_hist_bins": [0, 0.5, 1.01],
        "verify_hist_all": [2, 3],
        "verify_hist_unflagged": [1, 2],
        "fp_sample": {"n": 2, "below_0.7": 1},
    })
    _write_json(work / "screened" / "fw.counts.json", {
        "only_persona": False,
        "counts": {"examined": 5, "kept": 3, "policy_excluded": 1,
                   "reason:code_or_markup": 1},
    })
    _write_json(work / "screened" / "dclm.counts.json", {
        "only_persona": False,
        "counts": {"examined": 2, "kept": 1, "below_edu_threshold": 3,
                   "policy_excluded": 0},
    })
    (work / "final" / "fw.jsonl").write_text(
        '{"id":"a"}\n{"id":"b"}\n', encoding="utf-8")
    (work / "final" / "dclm.jsonl").write_text(
        '{"id":"c"}\n', encoding="utf-8")
    (work / "locked_eval_g1.log").write_text(
        'LOCKED_EVAL ' + json.dumps({
            "schema": "t64-locked-eval-scan-v1",
            "result": "HITS_FLAGGED",
            "total_hit_count": 1,
            "locked_eval_hit_count": {"train": 1, "val": 0},
            "exact_occurrences": 2,
            "distinct_hit_sha256": 1,
            "prompt_count": 2,
            "unique_encoded_variants": 4,
        }) + '\n', encoding="utf-8")

    metadata_dtype = np.dtype([
        ("source_id", "<u4"), ("shard_id", "<u4"), ("source_group_id", "<u4"),
        ("quality_score", "<f4"), ("quality_int", "u1"), ("policy_screen_version", "<u2"),
        ("near_dup_cluster_id", "<u8"), ("token_count", "<u4"), ("holdout_flag", "u1"),
        ("fasttext_score", "<f4"), ("language_score", "<f4"),
    ])
    metadata = np.zeros(3, dtype=metadata_dtype)
    metadata["source_id"] = [0, 0, 1]
    metadata["token_count"] = [10, 11, 12]
    np.save(root / "general.doc_spans.metadata.npy", metadata, allow_pickle=False)
    _write_json(root / "build_manifest.json", {
        "schema": "t64-document-superset-root-v1",
        "family": "general",
        "docs": 3,
        "input_files": ["fw.jsonl", "dclm.jsonl"],
        "registries": {
            "sources": [{"source_id": 0, "name": "fineweb"}, {"source_id": 1, "name": "dclm"}],
            "shards": [],
        },
    })
    sha_list = tmp_path / "SHA256SUMS.txt"
    sha_list.write_text("fixture\n", encoding="utf-8")
    old_drops = tmp_path / "old-g1-dropped-ids.txt"
    old_drops.write_text("b\nnot-kept\n", encoding="utf-8")

    receipt = render_receipt(work, root, sha_list, peak_rss_gb=0.75, old_dropped_ids=old_drops)

    assert "| 3 | 33 |" in receipt
    assert "| fineweb | 2 | 21 |" in receipt
    assert "| dclm | 1 | 12 |" in receipt
    assert "| 4 | 1 | 0 | 1 | 3 |" in receipt
    assert "| pass_a_s | 1.25 |" in receipt
    assert "| [0, 0.5) | 2 | 1 |" in receipt
    assert "| scratch_bytes | 1,024 |" in receipt
    assert "| peak_rss_gb | 0.75 |" in receipt
    assert "| 1 |" in receipt.split("## Old G1 drops retained by v2", 1)[1]
