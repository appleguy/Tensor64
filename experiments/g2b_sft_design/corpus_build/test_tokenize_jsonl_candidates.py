import hashlib
import json

import pyarrow.parquet as pq

from tokenize_jsonl_candidates import ID8, tokenize_jsonl


def test_jsonl_candidate_tokenization_keeps_nonfit_rights_and_parquet_pointer(tmp_path):
    source = tmp_path / "source.jsonl"
    parquet_out = tmp_path / "vault" / "candidate.parquet"
    manifest_out = tmp_path / "private" / "candidate.jsonl"
    raw_text = "  Cafe\u0301\r\nsource row  "
    source.write_text(json.dumps({"id": "row-a", "text": raw_text}) + "\n", encoding="utf-8")

    receipt = tokenize_jsonl(source, "current_p2", parquet_out, manifest_out, batch_size=1)
    manifest = json.loads(manifest_out.read_text(encoding="utf-8").splitlines()[0])
    parquet_row = pq.read_table(parquet_out).to_pylist()[0]

    assert receipt["rows"] == 1
    assert manifest["source"] == "current_p2"
    assert manifest["license"] is None
    assert "excluded from fit" in manifest["rights_note"]
    assert manifest["tok_counts"][ID8] > 0
    assert manifest["raw_sha256"] == hashlib.sha256(raw_text.encode()).hexdigest()
    assert manifest["content_hash"] == hashlib.sha256("Café\nsource row".encode()).hexdigest()
    assert manifest["utf8_bytes"] == len("Café\nsource row".encode())
    assert manifest["shard_offset"] == f"{parquet_out.resolve()}#row=0"
    assert parquet_row == {"doc_id": manifest["doc_id"], "text": "Café\nsource row"}


def test_jsonl_candidate_refuses_to_overwrite(tmp_path):
    source = tmp_path / "source.jsonl"
    parquet_out = tmp_path / "candidate.parquet"
    manifest_out = tmp_path / "candidate.jsonl"
    source.write_text(json.dumps({"text": "document"}) + "\n", encoding="utf-8")
    tokenize_jsonl(source, "source", parquet_out, manifest_out)

    try:
        tokenize_jsonl(source, "source", parquet_out, manifest_out)
    except FileExistsError:
        pass
    else:
        raise AssertionError("existing outputs must not be overwritten")
