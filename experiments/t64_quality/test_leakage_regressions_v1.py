"""SYNTHETIC-only leakage regressions. Does not import torch."""
import hashlib
import json
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_document_disjoint_corpus_v2 as b
import certify_sft_external_prompt_disjoint_v1 as c
import audit_contamination_independent_v1 as a


class FakeTokenizer:
    eos_token_id = 0

    def __len__(self):
        return 8192

    def encode(self, text, add_special_tokens=False):
        return [3, 4]


def prepare_build(tmp_path, monkeypatch, texts):
    source = tmp_path / "input.jsonl"
    source.write_text("".join(json.dumps({"text": text}) + "\n" for text in texts))
    tokenizer = tmp_path / "tokenizer"
    tokenizer.mkdir()
    (tokenizer / "tokenizer.json").write_text("synthetic")
    monkeypatch.setattr(b, "_load_tokenizer", lambda _: FakeTokenizer())
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    manifest = tmp_path / "sources.json"
    manifest.write_text(json.dumps({
        "schema": "t64-raw-document-source-list-v2",
        "tokenizer_sha256": sha(tokenizer / "tokenizer.json"),
        "source_files": [{"family": "general", "path": str(source),
                          "sha256": sha(source)}]}))
    return manifest, tokenizer


def test_s1_secondary_fingerprint_and_heldout_quarantine(tmp_path, monkeypatch):
    original = "The Moon is bright at dusk."
    altered = "the   moon is bright at dusk."
    manifest, tok = prepare_build(tmp_path, monkeypatch,
                                  [altered, "Unrelated third text."])
    original_sha = b.doc_text_spans({"text": original})[1]
    assert original_sha != b.doc_text_spans({"text": altered})[1]
    assert b.secondary_digest(original) == b.secondary_digest(altered)
    heldout = tmp_path / "heldout.json"
    heldout.write_text(json.dumps({
        "document_sha256": [original_sha],
        "normalized_text_sha256": [b.secondary_digest(original)]}))
    receipt = b.build(manifest, tok, tmp_path / "compiled", heldout)
    assert receipt["locked_heldout_secondary_excluded"] == 1
    assert receipt["secondary_heldout_list_supplied"] is True
    assert receipt["secondary_heldout_screen_complete"] is False
    assert receipt["newly_pinned_full_documents"] == 1


def test_s1_secondary_clash_is_flag_only(tmp_path, monkeypatch):
    manifest, tok = prepare_build(tmp_path, monkeypatch,
                                  ["Hello  World", "hello world"])
    receipt = b.build(manifest, tok, tmp_path / "compiled")
    assert receipt["newly_pinned_full_documents"] == 2
    assert receipt["secondary_normalized_clashes_flagged"] == 1
    assert sum(receipt["docs_by_family_split"].values()) == 2


def test_s1_legacy_heldout_hash_not_misreported_as_normalized(tmp_path, monkeypatch):
    manifest, tok = prepare_build(tmp_path, monkeypatch, ["Another document"])
    heldout = tmp_path / "heldout.json"
    heldout.write_text(json.dumps({"document_sha256": ["0" * 64]}))
    receipt = b.build(manifest, tok, tmp_path / "compiled", heldout)
    assert receipt["secondary_heldout_screen_complete"] is False


def test_s2_later_user_turn_blocked():
    messages = [
        {"role": "user", "content": "Discuss the weather."},
        {"role": "assistant", "content": "Fine."},
        {"role": "user", "content": "What color is the synthetic moon?"},
    ]
    late = hashlib.sha256(b"What color is the synthetic moon?").hexdigest()
    first = hashlib.sha256(b"Discuss the weather.").hexdigest()
    groups = c.all_user_prompt_groups(messages)
    assert groups == {first, late}
    assert not groups.isdisjoint({late})
    assert first != late


@pytest.mark.parametrize("n", [0, 1, 59, 60, 61, 100, 105, 106])
def test_s3_all_window_boundaries(n):
    starts = a.pretrain_window_starts(n, win=60, stride=45)
    assert len(starts) == len(set(starts))
    assert sorted(starts) == starts
    covered = {i for s in starts for i in range(s, min(n, s + 60))}
    assert covered == set(range(n))
    assert (starts[-1] if starts else None) == (max(0, n - 60) if n else None)


def test_s3_tail_reaches_audit(tmp_path):
    text = " ".join(f"token{i:03}" for i in range(100))
    p = tmp_path / "docs.jsonl"
    p.write_text(json.dumps({"text": text}) + "\n")

    class Index:
        def __init__(self):
            self.windows = []

        def check_text(self, words, tag, **kwargs):
            self.windows.append(words)
            return []

    idx = Index()
    a.audit_pretrain(idx, [p], lambda _: True, 1.0, 1996, [])
    assert idx.windows[-1] == a.words(text)[40:100]
