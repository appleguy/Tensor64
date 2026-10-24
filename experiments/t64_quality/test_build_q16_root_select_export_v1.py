from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, trainers, decoders

from experiments.t64_quality.document_corpus_view_v1 import METADATA_DTYPE
import experiments.t64_quality.build_q16_root_select_export_v1 as builder
from experiments.t64_quality.q16_disjointness_gate import audit_export


def _sha_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha_file(path: Path) -> str:
    return _sha_bytes(path.read_bytes())


def _make_tokenizer(path: Path, *, vocab_size: int, lowercase: bool = False,
                    wordpiece_decoder: bool = False) -> Tokenizer:
    corpus = ("alpha beta gamma heldout safe one two three four five\n" * 400)
    tok = Tokenizer(models.WordLevel(unk_token="<unk>"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.train_from_iterator([corpus], trainers.WordLevelTrainer(
        special_tokens=["<|endoftext|>", "<unk>"], min_frequency=1))
    if lowercase:
        tok.normalizer = normalizers.Lowercase()
    if wordpiece_decoder:
        tok.decoder = decoders.WordPiece(prefix="##", cleanup=False)
        tok.add_tokens(["##beta", "GAMMA"])
    while tok.get_vocab_size() < vocab_size:
        missing = vocab_size - tok.get_vocab_size()
        base = tok.get_vocab_size()
        tok.add_tokens([f"<unused_{base + i:05d}>" for i in range(missing)])
    assert tok.get_vocab_size() == vocab_size
    assert tok.token_to_id("<|endoftext|>") == 0
    tok.save(str(path))
    return tok


def _fixture(base: Path, monkeypatch) -> dict[str, Path | list[str]]:
    root = base / "root"
    root.mkdir()
    t8_path = base / "frozen8k.tokenizer.json"
    t16_path = base / "q16.tokenizer.json"
    t8 = _make_tokenizer(t8_path, vocab_size=8192, wordpiece_decoder=True)
    t16 = _make_tokenizer(t16_path, vocab_size=16384, lowercase=True)
    monkeypatch.setattr(builder, "FROZEN8K_TOKENIZER_SHA256", _sha_file(t8_path))
    q16_sha = _sha_file(t16_path)
    monkeypatch.setattr(builder, "Q16_TOKENIZER_SHA256", q16_sha)

    specs = [
        ("holdout", 0, 0), ("alpha", 1, 0), ("beta", 2, 0), ("gamma", 4, 0),
        ("safe", 0, 50), ("one", 0, 0), ("two", 0, 0), ("three", 0, 0),
        ("four", 0, 0), ("five", 0, 0),
    ]
    documents: list[list[int]] = []
    raw_texts: list[str] = []
    for ordinal, (text, flag, near_dup) in enumerate(specs):
        if ordinal == 5:  # WordPiece decoder removes the ## prefix; 8K re-encode differs.
            ids = [int(t8.token_to_id("alpha")), int(t8.token_to_id("##beta"))]
        elif ordinal == 6:  # 8K preserves case, Q16 lowercases on encode and fails decode round-trip.
            ids = t8.encode("GAMMA", add_special_tokens=False).ids
        else:
            ids = t8.encode(text, add_special_tokens=False).ids
        decoded = t8.decode(ids, skip_special_tokens=False)
        raw_texts.append(decoded)
        documents.append([*ids, 0])

    tokens = np.concatenate([np.asarray(doc, dtype="<u2") for doc in documents])
    tokens.tofile(root / "general.bin")
    starts = np.asarray([sum(len(doc) for doc in documents[:i]) for i in range(len(documents))], dtype="<i8")
    lengths = np.asarray([len(doc) for doc in documents], dtype="<i8")
    metadata = np.zeros(len(documents), dtype=METADATA_DTYPE)
    hashes = []
    for i, ((_, flag, near_dup), text) in enumerate(zip(specs, raw_texts)):
        metadata[i]["token_count"] = lengths[i]
        metadata[i]["holdout_flag"] = flag
        metadata[i]["near_dup_cluster_id"] = near_dup
        hashes.append(hashlib.sha256(text.encode("utf-8")).digest())
    np.save(root / "general.doc_spans.start.npy", starts, allow_pickle=False)
    np.save(root / "general.doc_spans.length.npy", lengths, allow_pickle=False)
    np.save(root / "general.doc_spans.metadata.npy", metadata, allow_pickle=False)
    (root / "general.doc_spans.sha256.bin").write_bytes(b"".join(hashes))

    files = {}
    for name in ("general.bin", "general.doc_spans.start.npy", "general.doc_spans.length.npy",
                 "general.doc_spans.metadata.npy", "general.doc_spans.sha256.bin"):
        path = root / name
        files[name] = {"bytes": path.stat().st_size, "sha256": _sha_file(path)}
    manifest = {"schema": "t64-document-superset-root-v1", "pretrain_only": True,
                "docs": len(documents), "tokens": int(tokens.size),
                "tokenizer": {"vocab_size": 8192, "dtype": "uint16",
                              "sha256": _sha_file(t8_path)}, "files": files}
    (root / "build_manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    root_sha = _sha_file(root / "build_manifest.json")
    monkeypatch.setattr(builder, "G1_ROOT_MANIFEST_SHA256", root_sha)

    view = base / "train"
    view.mkdir()
    ordinal_path = view / "train_general.view_doc_ordinals.npy"
    np.save(ordinal_path, np.arange(len(documents), dtype="<i8"), allow_pickle=False)
    receipt = {"schema": "t64-document-view-receipt-v1", "split": "train", "family": "general",
               "root_manifest_sha256": root_sha,
               "index_path": ordinal_path.name, "index_sha256": _sha_file(ordinal_path),
               "index_count": len(documents), "selection_order": "ascending global document ordinal",
               "index_dtype": "little-endian int64 global document ordinal"}
    receipt_path = view / "train_general.view_receipt.json"
    receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
    monkeypatch.setattr(builder, "G1_TRAIN_VIEW_INDEX_SHA256", _sha_file(ordinal_path))

    heldout_sha = hashlib.sha256(raw_texts[0].encode("utf-8")).hexdigest()
    candidate_rows = [{"doc_sha256": heldout_sha, "utf8_bytes": 1,
                       "q16_tokens_excluding_eos": 1}]
    for i in range(1023):
        candidate_rows.append({"doc_sha256": hashlib.sha256(f"not-in-train-{i}".encode()).hexdigest(),
                               "utf8_bytes": 1, "q16_tokens_excluding_eos": 1})
    candidate = {"schema": "t64-q16-bpb-document-candidate-v1",
                 "root_manifest_sha256": root_sha, "q16_tokenizer_sha256": q16_sha,
                 "train_view_index_sha256": _sha_file(ordinal_path),
                 "counts": {"utf8_bytes_total": 1024, "q16_tokens_no_eos": 1024},
                 "rows": candidate_rows}
    candidate_path = base / "candidate.json"
    candidate_path.write_text(json.dumps(candidate), encoding="utf-8")
    monkeypatch.setattr(builder, "HELDOUT_CANDIDATE_SHA256", _sha_file(candidate_path))
    return {"root": root, "view": receipt_path, "t8": t8_path, "t16": t16_path,
            "candidate": candidate_path, "texts": raw_texts, "q16_sha": q16_sha}


def _build(paths, output: Path, target: int = 10):
    return builder.build_q16_export(paths["root"], paths["view"], paths["candidate"],
                                    paths["t8"], paths["t16"], output,
                                    target_bytes=target, q16_sha256=paths["q16_sha"])


def test_deterministic_create_only_selection_and_gate_pass(tmp_path: Path, monkeypatch) -> None:
    paths = _fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(builder, "_rank", lambda ordinal, _sha: ordinal.to_bytes(8, "little"))
    monkeypatch.setattr(builder, "PREFIX_BYTES", (1, 5, 10, 20))
    out_a, out_b = tmp_path / "out_a", tmp_path / "out_b"
    receipt = _build(paths, out_a)
    _build(paths, out_b)

    files_a = {p.name: p.read_bytes() for p in out_a.iterdir() if p.is_file()}
    files_b = {p.name: p.read_bytes() for p in out_b.iterdir() if p.is_file()}
    assert files_a == files_b
    assert receipt["skipped"]["heldout_hit"] == 1
    assert receipt["skipped"]["holdout_flag"] == 1
    assert receipt["skipped"]["locked_eval_flag"] == 1
    assert receipt["skipped"]["persona_flag"] == 1
    assert receipt["skipped"]["near_dup_cluster"] == 1
    assert receipt["skipped"]["8k_round_trip"] == 1
    assert receipt["skipped"]["q16_round_trip"] == 1

    cumulative = np.load(out_a / "doc_cumulative_bytes.npy", allow_pickle=False)
    assert np.all(cumulative[1:] > cumulative[:-1])
    for key, row in receipt["prefix_offsets"].items():
        target = int(key)
        if target <= cumulative[-1]:
            index = int(np.searchsorted(cumulative, target, side="left"))
            assert row["document_index"] == index
            assert row["actual_cumulative_bytes"] == int(cumulative[index])
    assert receipt["prefix_offsets"]["1"]["document_index"] == 0
    assert receipt["prefix_offsets"]["20"]["actual_cumulative_bytes"] is None

    candidate = json.loads(paths["candidate"].read_text())
    # The copied gate resolves its sidecar filename against the current directory.
    monkeypatch.chdir(out_a)
    result = audit_export(candidate, out_a, out_a / "selected_training_source_receipt.json")
    assert result["exact_content_hits"] == 0
    assert result["train_document_count"] == len(cumulative)
    assert "selected_doc_hashes.txt" in files_a
    ids = np.fromfile(out_a / "train_0000.bin", dtype="<u2")
    assert len(ids) == receipt["selected_tokens_including_eos"]
    assert np.all(np.load(out_a / "train.doc_spans.length.npy") > 0)
    with pytest.raises(FileExistsError):
        _build(paths, out_a)


def test_rank_key_uses_tag_little_endian_ordinal_and_source_hash() -> None:
    source_sha = "12" * 32
    expected = hashlib.sha256(b"q16-train-select-v1\x00" + struct.pack("<Q", 17) + bytes.fromhex(source_sha)).digest()
    assert builder._rank(17, source_sha) == expected


@pytest.mark.parametrize("tamper", ["hash_file", "manifest"])
def test_gate_rejects_tampered_export_binding(tmp_path: Path, monkeypatch, tamper: str) -> None:
    paths = _fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(builder, "_rank", lambda ordinal, _sha: ordinal.to_bytes(8, "little"))
    output = tmp_path / "export"
    _build(paths, output)
    candidate = json.loads(paths["candidate"].read_text())
    if tamper == "hash_file":
        with (output / "selected_doc_hashes.txt").open("a", encoding="ascii") as stream:
            stream.write("0" * 64 + "\n")
    else:
        manifest_path = output / "export_manifest.json"
        manifest = json.loads(manifest_path.read_text())
        manifest["tokenizer"]["vocab_size"] = 8192
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.chdir(output)
    with pytest.raises((ValueError, KeyError)):
        audit_export(candidate, output, output / "selected_training_source_receipt.json")
