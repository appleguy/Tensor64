import hashlib
import shutil
import sqlite3
import json
from pathlib import Path

import pytest

from experiments.g2b_sft_design.p2_general_store import P2GeneralStore, build, build_resumable
from experiments.g2b_sft_design.p2_store_audit import audit_store
from experiments.g2b_sft_design.p2_general_replay import P2GeneralReplay
from experiments.g2b_sft_design.templates import load_tokenizer, text_ids


TOKENIZER = Path("experiments/g2b_tokenizer/p1_v1/tokenizer.json")


def test_p2_store_pins_original_bytes_and_rejects_overwrite(tmp_path):
    if not TOKENIZER.exists():
        pytest.skip("candidate tokenizer unavailable")
    digest = lambda b: hashlib.sha256(b).hexdigest()
    tok = load_tokenizer(TOKENIZER)
    contents = ["Original text about science.", "Second document with a different source."]
    binary = tmp_path / "TRAIN.utf8.bin"
    binary.write_bytes(b"".join(s.encode() for s in contents))
    rows, offset = [], 0
    for i, text in enumerate(contents):
        raw = text.encode()
        rows.append({"schema": "t64-p1-original-utf8-v2", "role": "train", "split": "TRAIN",
                     "exclusion": None, "rights": {"private_research_only_release_unreviewed": False},
                     "original_utf8": {"path": str(binary), "offset": offset, "length": len(raw)},
                     "byte_len": len(raw), "doc_id": f"doc-{i}", "sha256": digest(raw),
                     "source": "dclm", "source_family": f"family-{i}", "topic_class": "science",
                     "content_tokens": len(text_ids(tok, text))})
        offset += len(raw)
    manifest = tmp_path / "TRAIN.jsonl"
    manifest.write_text("".join(json.dumps(row) + "\n" for row in rows))
    tok_sha = digest(TOKENIZER.read_bytes())
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps({"schema": "t64-p2-original-utf8-admission-v1", "status": "UNCLEAN",
        "admission_verdict": "PASS", "tokenizer_sha256": tok_sha,
        "output_files": {"TRAIN.jsonl": {"sha256": digest(manifest.read_bytes())}},
        "roles": {"TRAIN": {"documents": len(rows), "measured_unique_content_tokens":
                             sum(row["content_tokens"] for row in rows)}}}))
    receipt_sha = digest(receipt.read_bytes())
    output = tmp_path / "store.sqlite"
    result = build(tmp_path, receipt_sha, TOKENIZER, tok_sha, output)
    assert result["documents"] == 2 and not result["bounded"] and not result["production_qualified"]
    audit = audit_store(tmp_path, receipt_sha, TOKENIZER, tok_sha, output, result["store_sha256"])
    assert audit["status"] == "PASS" and audit["documents"] == 2 and not audit["bounded"]
    bounded_path = tmp_path / "bounded.sqlite"
    bounded_result = build(tmp_path, receipt_sha, TOKENIZER, tok_sha, bounded_path, limit=1)
    bounded_audit = audit_store(tmp_path, receipt_sha, TOKENIZER, tok_sha, bounded_path,
                                bounded_result["store_sha256"])
    assert bounded_audit["documents"] == 1 and bounded_audit["bounded"]
    damaged_store = tmp_path / "damaged-store.sqlite"
    shutil.copyfile(output, damaged_store)
    with sqlite3.connect(damaged_store) as db:
        blob = db.execute("SELECT tokens FROM documents WHERE ordinal=1").fetchone()[0]
        db.execute("UPDATE documents SET tokens=? WHERE ordinal=1",
                   (bytes([blob[0] ^ 1]) + blob[1:],))
    with pytest.raises(ValueError, match="row differs from source"):
        audit_store(tmp_path, receipt_sha, TOKENIZER, tok_sha, damaged_store,
                    digest(damaged_store.read_bytes()))
    with pytest.raises(ValueError, match="store hash mismatch"):
        audit_store(tmp_path, receipt_sha, TOKENIZER, tok_sha, damaged_store, result["store_sha256"])
    missing_row = tmp_path / "missing-row.sqlite"
    shutil.copyfile(output, missing_row)
    with sqlite3.connect(missing_row) as db:
        db.execute("DELETE FROM documents WHERE ordinal=1")
    with pytest.raises(ValueError, match="row differs from source"):
        audit_store(tmp_path, receipt_sha, TOKENIZER, tok_sha, missing_row,
                    digest(missing_row.read_bytes()))
    store = P2GeneralStore(output, result["store_sha256"])
    record = store.document(1)
    assert record["doc_id"] == "doc-1" and record["source_family"] == "family-1"
    assert record["tokens"].tolist() == [0, *text_ids(tok, contents[1]), 1]
    def phase_view(phase, families):
        payload = json.dumps({"schema": "t64-p2-source-view-v1", "role": "TRAIN",
                              "phase": phase, "store_sha256": store.sha256,
                              "receipt_sha256": receipt_sha,
                              "sources": [{"source": "dclm", "source_family": family}
                                          for family in families]}).encode()
        return payload, digest(payload)

    stable, decay = phase_view("stable", ["family-0"]), phase_view("decay", ["family-0", "family-1"])
    phase_replay = P2GeneralReplay(store, 4, "a" * 64, seed=7)
    phase_replay.bind_source_view(*stable)
    for _ in range(2):
        assert phase_replay.draw()["source_family"] == "family-0"
    exposures = phase_replay.pool.exposures.copy()
    phase_replay.bind_source_view(*decay)
    assert (phase_replay.pool.exposures == exposures).all()
    saved_phase = phase_replay.state()
    resumed_phase = P2GeneralReplay(store, 4, "a" * 64, seed=99)
    resumed_phase.bind_source_view(*decay)
    resumed_phase.set_state(saved_phase)
    for _ in range(4):
        assert phase_replay.draw()["ordinal"] == resumed_phase.draw()["ordinal"]
    wrong_phase = P2GeneralReplay(store, 4, "a" * 64)
    wrong_phase.bind_source_view(*stable)
    with pytest.raises(ValueError, match="binding changed"):
        wrong_phase.set_state(saved_phase)
    with pytest.raises(ValueError, match="hash mismatch"):
        phase_replay.bind_source_view(stable[0], "f" * 64)
    with pytest.raises(ValueError, match="source missing"):
        phase_replay.bind_source_view(*phase_view("stable", ["not-present"]))
    altered = json.loads(stable[0])
    altered["role"] = "EVAL"
    payload = json.dumps(altered).encode()
    with pytest.raises(ValueError, match="binding mismatch"):
        phase_replay.bind_source_view(payload, digest(payload))
    altered["role"] = "TRAIN"
    altered["receipt_sha256"] = "0" * 64
    payload = json.dumps(altered).encode()
    with pytest.raises(ValueError, match="binding mismatch"):
        phase_replay.bind_source_view(payload, digest(payload))
    assert phase_replay.pool.view_binding == decay[1]
    replay = P2GeneralReplay(store, 4, "a" * 64, seed=7, left_len=2)
    replay.draw()
    saved = replay.state()
    restored = P2GeneralReplay(store, 4, "a" * 64, seed=99, left_len=2)
    restored.set_state(saved)
    expected, actual = replay.draw(), restored.draw()
    for key in ("ordinal", "doc_id", "start", "stop"):
        assert expected[key] == actual[key]
    for key in ("x", "y", "left"):
        assert (expected[key] == actual[key]).all()
    source = store.document(expected["document"])["tokens"]
    start, stop = expected["start"], expected["stop"]
    assert expected["x"][:stop-start].tolist() == source[start:stop].tolist()
    assert expected["y"][:stop-start].tolist() == source[start+1:stop+1].tolist()
    with pytest.raises(ValueError, match="binding changed"):
        P2GeneralReplay(store, 4, "b" * 64).set_state(saved)
    while replay.pool.remaining:
        replay.draw()
    assert (replay.pool.exposures == 4).all()
    assert replay.consumed_targets() == 4 * sum(
        replay.pool.locate(i)[2] - replay.pool.locate(i)[1]
        for i in range(len(replay.pool.exposures)))
    with pytest.raises(RuntimeError, match="exhausted"):
        replay.draw()
    with pytest.raises(IndexError):
        store.document(2)
    with pytest.raises(FileExistsError):
        build(tmp_path, receipt_sha, TOKENIZER, tok_sha, output, limit=1)
    staged, resumed = tmp_path / "stage.sqlite", tmp_path / "resumed.sqlite"
    def interrupt(count):
        assert count == 1
        raise RuntimeError("simulated interruption")
    with pytest.raises(RuntimeError, match="simulated interruption"):
        build_resumable(tmp_path, receipt_sha, TOKENIZER, tok_sha, resumed, staged,
                        batch_size=1, checkpoint=interrupt)
    assert staged.exists() and not resumed.exists()
    damaged_prefix = tmp_path / "damaged-prefix.sqlite"
    shutil.copyfile(staged, damaged_prefix)
    with sqlite3.connect(damaged_prefix) as db:
        blob = db.execute("SELECT tokens FROM documents WHERE ordinal=0").fetchone()[0]
        db.execute("UPDATE documents SET tokens=? WHERE ordinal=0",
                   (bytes([blob[0] ^ 1]) + blob[1:],))
    with pytest.raises(ValueError, match="committed prefix differs"):
        build_resumable(tmp_path, receipt_sha, TOKENIZER, tok_sha,
                        tmp_path / "damaged-prefix-output.sqlite", damaged_prefix)
    assert not (tmp_path / "damaged-prefix-output.sqlite").exists()
    with pytest.raises(ValueError, match="binding changed"):
        build_resumable(tmp_path, receipt_sha, TOKENIZER, tok_sha, resumed, staged, limit=1)
    recovered = build_resumable(tmp_path, receipt_sha, TOKENIZER, tok_sha, resumed, staged,
                                batch_size=1)
    recovered_store = P2GeneralStore(resumed, recovered["store_sha256"])
    assert recovered["documents"] == 2
    for i in range(2):
        assert recovered_store.document(i)["tokens"].tolist() == store.document(i)["tokens"].tolist()
    assert staged.exists()
    complete_copy = tmp_path / "complete-copy.sqlite"
    shutil.copyfile(staged, complete_copy)
    published_again = build_resumable(tmp_path, receipt_sha, TOKENIZER, tok_sha,
                                      tmp_path / "published-again.sqlite", complete_copy)
    assert published_again["documents"] == 2
    damaged_complete = tmp_path / "damaged-complete.sqlite"
    shutil.copyfile(staged, damaged_complete)
    with sqlite3.connect(damaged_complete) as db:
        db.execute("UPDATE documents SET source='changed' WHERE ordinal=1")
    with pytest.raises(ValueError, match="committed prefix differs"):
        build_resumable(tmp_path, receipt_sha, TOKENIZER, tok_sha,
                        tmp_path / "damaged-complete-output.sqlite", damaged_complete)
    assert not (tmp_path / "damaged-complete-output.sqlite").exists()
    damaged_metadata = tmp_path / "damaged-metadata.sqlite"
    shutil.copyfile(staged, damaged_metadata)
    with sqlite3.connect(damaged_metadata) as db:
        db.execute("UPDATE metadata SET value=? WHERE key='production_qualified'", ("true",))
    with pytest.raises(ValueError, match="metadata mismatch"):
        build_resumable(tmp_path, receipt_sha, TOKENIZER, tok_sha,
                        tmp_path / "damaged-metadata-output.sqlite", damaged_metadata)
    assert not (tmp_path / "damaged-metadata-output.sqlite").exists()
    binary.write_bytes(b"x" * offset)
    with pytest.raises(ValueError, match="original bytes mismatch"):
        audit_store(tmp_path, receipt_sha, TOKENIZER, tok_sha, output, result["store_sha256"])
    with pytest.raises(ValueError, match="original bytes mismatch"):
        build(tmp_path, receipt_sha, TOKENIZER, tok_sha, tmp_path / "rejected.sqlite")
    assert not (tmp_path / "rejected.sqlite").exists()
    with pytest.raises(ValueError, match="store hash mismatch"):
        P2GeneralStore(output, "0" * 64)
