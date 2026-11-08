"""Read-only P2 binding for G2-B (PREREG, training materialization).

The caller must freeze the audit receipt SHA as part of the run binding. This
checks an existing full-store audit; it neither performs that audit nor admits
chat, grants source rights, or authorizes a run. The store must remain immutable
between this check and all subsequent reads.
"""
from pathlib import Path
import hashlib
import json

from experiments.g2b_sft_design.admitted_cpu_canary import sha
from experiments.g2b_sft_design.p2_general_store import P2GeneralStore
from experiments.g2b_sft_design.source_catalog import _check_sha

P2_RECEIPT = "1095cbec50b0eb4a6fce1b5bba89e3be1d18c6de070c0d8c1c9b20a6f81d477d"
P2_CHECKER = "3cee9bf4d224bc6e66b4a25a896fba0a3b5fc2701cd15e45be17f9dcff7d05da"
TOKENIZER = "21e89114cd76327fb4e310f298cd1b9942c6ddc57eb0d2217dbf992c6ed83f4c"
TRAIN = "11bd54e9c89a824eda1f74bd32262eb6a4b23478a4f5755d9026d4eec3710865"
DOCUMENTS = 789952
TOKENS = 851765788


def _pinned_json(path, digest):
    _check_sha(digest)
    path = Path(path)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"P2 binding hash mismatch: {path.name}")
    value = json.loads(data)
    if not isinstance(value, dict):
        raise ValueError("P2 binding must be a JSON object")
    return value


def open_production_p2(*, root, tokenizer, store, store_sha256, audit, audit_sha256):
    """Verify the frozen original P2, checker and full-store audit bindings.

    ``audit`` is the output of p2_store_audit.audit_store, frozen by its hash.
    A bounded/synthetic audit, changed original receipt, checker, tokenizer or
    store, or an inconsistent TRAIN count is rejected. No EVAL bytes are read.
    """
    root = Path(root)
    receipt = _pinned_json(root / "receipt.json", P2_RECEIPT)
    checker = _pinned_json(root / "checker_receipt.json", P2_CHECKER)
    if sha(Path(tokenizer)) != TOKENIZER:
        raise ValueError("P2 tokenizer hash mismatch")
    if (receipt.get("schema") != "t64-p2-original-utf8-admission-v1"
            or receipt.get("status") != "UNCLEAN" or receipt.get("admission_verdict") != "PASS"
            or receipt.get("tokenizer_sha256") != TOKENIZER
            or receipt.get("output_files", {}).get("TRAIN.jsonl", {}).get("sha256") != TRAIN
            or receipt.get("roles", {}).get("TRAIN", {}).get("documents") != DOCUMENTS
            or receipt.get("roles", {}).get("TRAIN", {}).get("measured_unique_content_tokens") != TOKENS):
        raise ValueError("P2 original admission binding mismatch")
    if (checker.get("schema") != "t64-p2-independent-check-v1" or checker.get("status") != "PASS"
            or checker.get("tokenizer_sha256") != TOKENIZER
            or checker.get("independently_remeasured_content_tokens") != TOKENS
            or checker.get("roles", {}).get("TRAIN", {}).get("documents") != DOCUMENTS):
        raise ValueError("P2 independent checker binding mismatch")
    audit_result = _pinned_json(audit, audit_sha256)
    expected = {"status": "PASS", "role": "TRAIN", "documents": DOCUMENTS,
                "content_tokens": TOKENS, "bounded": False, "store_sha256": store_sha256,
                "receipt_sha256": P2_RECEIPT, "tokenizer_sha256": TOKENIZER,
                "manifest_sha256": TRAIN, "production_qualified": False}
    if audit_result != expected:
        raise ValueError("P2 full-store audit binding mismatch")
    opened = P2GeneralStore(store, store_sha256)
    expected_metadata = {"version": 1, "status": "UNCLEAN", "role": "TRAIN",
                         "receipt_sha256": P2_RECEIPT, "tokenizer_sha256": TOKENIZER,
                         "manifest_sha256": TRAIN, "documents": DOCUMENTS,
                         "content_tokens": TOKENS, "bounded": False, "production_qualified": False}
    if opened.metadata != expected_metadata:
        raise ValueError("P2 full-store metadata binding mismatch")
    return opened
