import hashlib
import json

import pytest

from experiments.g2b_sft_design import production_p2_binding as binding


def test_binding_rejects_bounded_and_tampered_audits(tmp_path, monkeypatch):
    def write(name, value):
        path = tmp_path / name
        path.write_text(json.dumps(value))
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    tok = tmp_path / "tokenizer.json"
    tok.write_text("tokenizer")
    tok_sha = hashlib.sha256(tok.read_bytes()).hexdigest()
    monkeypatch.setattr(binding, "TOKENIZER", tok_sha)
    monkeypatch.setattr(binding, "TRAIN", "a" * 64)
    monkeypatch.setattr(binding, "DOCUMENTS", 2)
    monkeypatch.setattr(binding, "TOKENS", 12)
    _, receipt_sha = write("receipt.json", {"schema": "t64-p2-original-utf8-admission-v1",
        "status": "UNCLEAN", "admission_verdict": "PASS", "tokenizer_sha256": tok_sha,
        "output_files": {"TRAIN.jsonl": {"sha256": binding.TRAIN}},
        "roles": {"TRAIN": {"documents": 2, "measured_unique_content_tokens": 12}}})
    monkeypatch.setattr(binding, "P2_RECEIPT", receipt_sha)
    _, checker_sha = write("checker_receipt.json", {"schema": "t64-p2-independent-check-v1",
        "status": "PASS", "tokenizer_sha256": tok_sha, "independently_remeasured_content_tokens": 12,
        "roles": {"TRAIN": {"documents": 2}}})
    monkeypatch.setattr(binding, "P2_CHECKER", checker_sha)
    store_sha = "b" * 64
    meta = {"version": 1, "status": "UNCLEAN", "role": "TRAIN", "receipt_sha256": receipt_sha,
        "tokenizer_sha256": tok_sha, "manifest_sha256": binding.TRAIN, "documents": 2,
        "content_tokens": 12, "bounded": False, "production_qualified": False}
    class Store:
        def __init__(self, path, digest):
            assert digest == store_sha
            self.metadata = meta.copy()
    monkeypatch.setattr(binding, "P2GeneralStore", Store)
    audit = {"status": "PASS", "role": "TRAIN", "documents": 2, "content_tokens": 12,
        "bounded": False, "store_sha256": store_sha, "receipt_sha256": receipt_sha,
        "tokenizer_sha256": tok_sha, "manifest_sha256": binding.TRAIN, "production_qualified": False}
    audit_path, audit_sha = write("audit.json", audit)
    kw = dict(root=tmp_path, tokenizer=tok, store=tmp_path / "store", store_sha256=store_sha,
              audit=audit_path, audit_sha256=audit_sha)
    assert binding.open_production_p2(**kw).metadata == meta
    audit["bounded"] = True
    _, kw["audit_sha256"] = write("audit.json", audit)
    with pytest.raises(ValueError, match="full-store audit"):
        binding.open_production_p2(**kw)
    audit_path.write_text("{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        binding.open_production_p2(**kw)
