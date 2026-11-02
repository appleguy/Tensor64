#!/usr/bin/env python3
"""Read-only, aggregate-only preflight for FOUR teacher-specific ASCII16K students.

This audits pins and legacy role receipts, and optionally screens a NEW private
source-role index. It NEVER issues a training, teacher-load, or data-clearance
authorization. No source text, document IDs or per-row details are printed.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REGISTRY = ROOT / "teacher_registry_v1/TEACHER_MODELS.json"
PRIVATE = Path("/Volumes/NVM/Tensor64-Private/working/training_panel")
STUDENTS = PRIVATE / "distillation_tokenizer_20261022/selected_per_teacher_students_v1_run01"
LEGACY = PRIVATE / "lightning16k_role_receipts_v1/materialization.json"
NAMES = {
    "nemotron35_lightning": "Nemotron35",
    "groot19": "Groot19",
    "qwen36_35b_a3b": "Qwen36",
    "ling3_tiny": "LingTiny",
}
ROLES = ("train", "selection", "confirmation", "lockbox")
SHA = re.compile(r"^[0-9a-f]{64}$")
INDEX_FIELDS = {
    "doc_hmac", "content_sha256", "source_family_hmac",
    "semantic_cluster_hmac", "role", "rights_scope", "rights_evidence_sha256",
}


def unique_pairs(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError("duplicate JSON key")
        result[k] = v
    return result


def no_constant(value):
    raise ValueError("nonfinite JSON constant")


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"),
                      object_pairs_hook=unique_pairs, parse_constant=no_constant)


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verified_students(registry, student_dir):
    selected = registry["current_selected_student_portfolio"]
    models = selected["models"]
    if set(models) != set(NAMES) or selected["old_ultra_selected"] is not False:
        raise ValueError("registry does not select exactly four new student tokenizers")
    if selected["student_model_training_authorized"] is not False:
        raise ValueError("unexpected registry model-training authority state")
    digests = {}
    for key, stem in NAMES.items():
        path = student_dir / (stem + "_OPTIMIZED_ASCII16K_STUDENT_UNTRAINED.tokenizer.json")
        actual = sha_file(path)
        claimed = models[key]["tokenizer_sha256"]
        if actual != claimed or not SHA.fullmatch(actual):
            raise ValueError("private selected student SHA mismatch: " + key)
        digests[key] = actual
    if len(set(digests.values())) != 4:
        raise ValueError("selected tokenizer IDs are not four distinct artifacts")
    return digests


def verify_legacy_role_manifest(path):
    doc = read_json(path)
    if doc.get("schema") != "t64-lightning16k-role-receipt-materialization-v1":
        raise ValueError("unexpected historical membership schema")
    counts = doc.get("role_counts")
    pins = doc.get("receipt_sha256")
    if not isinstance(counts, dict) or set(counts) != set(ROLES):
        raise ValueError("historical role counts missing")
    if not isinstance(pins, dict) or set(pins) != set(ROLES):
        raise ValueError("historical receipt pins missing")
    for role in ROLES:
        if not isinstance(counts[role], int) or counts[role] < 1:
            raise ValueError("invalid historical role count")
        if not SHA.fullmatch(str(pins[role])):
            raise ValueError("invalid historical receipt SHA")
        if sha_file(path.parent / (role + ".receipt.json")) != pins[role]:
            raise ValueError("historical role receipt changed: " + role)
    if doc.get("label") != "UNCLEAN / owner-accepted residual risk":
        raise ValueError("historical contamination qualifier changed")
    return {
        "role_counts": counts,
        "historical_tokenizer_sha256": doc.get("selected_tokenizer_sha256"),
        "receipt_hashes_rechecked": 4,
        "metadata_sha256": sha_file(path),
    }


def audit_private_index(path):
    """Screen an externally prepared PRIVATE JSONL. Never certify its claims.

    source_family_hmac must group publisher/host lineage across roles;
    semantic_cluster_hmac must come from an independent content audit.
    Neither is established merely by supplying equal-looking strings.
    """
    seen = {k: {} for k in ("doc_hmac", "content_sha256",
                             "source_family_hmac", "semantic_cluster_hmac")}
    counts = {role: 0 for role in ROLES}
    violations = {k: 0 for k in (
        "bad_schema_or_rights", "duplicate_document", "duplicate_content",
        "cross_role_source_family", "cross_role_semantic_cluster")}
    with Path(path).open("r", encoding="utf-8") as source:
        for line in source:
            if not line.strip():
                violations["bad_schema_or_rights"] += 1
                continue
            try:
                row = json.loads(line, object_pairs_hook=unique_pairs,
                                 parse_constant=no_constant)
                if not isinstance(row, dict) or set(row) != INDEX_FIELDS:
                    raise ValueError("missing/extra keys")
                if any(not isinstance(row[f], str) or not SHA.fullmatch(row[f])
                       for f in seen):
                    raise ValueError("invalid opaque identifier")
                if not isinstance(row["rights_evidence_sha256"], str) or \
                        not SHA.fullmatch(row["rights_evidence_sha256"]):
                    raise ValueError("invalid rights evidence pointer")
                role = row["role"]
                expected_right = ("private_train_approved" if role == "train"
                                  else "private_evaluation_approved")
                if role not in ROLES or row["rights_scope"] != expected_right:
                    raise ValueError("not train/evaluation-authorized")
            except (ValueError, TypeError, KeyError):
                violations["bad_schema_or_rights"] += 1
                continue
            counts[role] += 1
            for field, violation in (
                ("doc_hmac", "duplicate_document"),
                ("content_sha256", "duplicate_content"),
                ("source_family_hmac", "cross_role_source_family"),
                ("semantic_cluster_hmac", "cross_role_semantic_cluster"),
            ):
                val = row[field]
                first_role = seen[field].get(val)
                if first_role is not None:
                    if field in ("doc_hmac", "content_sha256") or first_role != role:
                        violations[violation] += 1
                else:
                    seen[field][val] = role
    return {
        "role_counts": counts,
        "violations": violations,
        "structural_pass": all(counts.values()) and not any(violations.values()),
        "index_sha256": sha_file(path),
        "semantic_and_rights_independently_certified": False,
    }


def build_report(args):
    registry = read_json(args.registry)
    digests = verified_students(registry, args.students)
    old = verify_legacy_role_manifest(args.legacy)
    if old["historical_tokenizer_sha256"] in digests.values():
        raise ValueError("historical dataset wrongly appears bound to a selected tokenizer")
    candidate = audit_private_index(args.private_index) if args.private_index else None
    blockers = [
        "Historical Q16 role receipts and token shards are for old Ultra IDs; four independent new-student re-encodes/replays absent.",
        "Historical membership lacks source-family and semantic-disjoint certification; 178 train and 4 validation legacy hits still unmapped.",
        "Stage A/B are previously viewed candidate panels; no fresh semantic/publisher-disjoint confirmation and sealed lockbox.",
        "Rights/terms/provenance for actual four-student TRAIN rows and teacher-generated labels require independent review; research-only 27K and C1 scoring-only are prohibited.",
        "Four embedding/output heads are untrained; registry training authorization=false and no GPU/teacher admission is granted.",
    ]
    if candidate is None:
        blockers.insert(0, "No new four-student private source-family/semantic-role index supplied.")
    elif not candidate["structural_pass"]:
        blockers.insert(0, "Private candidate source-role index fails structural, rights-scope or cross-role disjointness gates.")
    else:
        blockers.insert(0, "Candidate index structural check only; independent rights, semantic, lineage and freeze attestations still required.")
    return {
        "schema": "t64-four-student-source-readiness-v1",
        "result": "BLOCKED_NOT_TRAINING_CLEARED",
        "verified_teacher_student_tokenizers": digests,
        "selected_count": 4,
        "legacy_role_receipts": old,
        "candidate_index": candidate,
        "blockers": blockers,
        "independent_data_clearance": False,
        "model_weights_trained": False,
        "training_or_inference_admitted": False,
        "privacy": "aggregate_only_no_raw_text_or_row_ids",
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--registry", type=Path, default=REGISTRY)
    ap.add_argument("--students", type=Path, default=STUDENTS)
    ap.add_argument("--legacy", type=Path, default=LEGACY)
    ap.add_argument("--private-index", type=Path,
                    help="optional external reviewed private JSONL; never commit it")
    ap.add_argument("--output", type=Path, help="safe aggregate JSON receipt")
    args = ap.parse_args(argv)
    try:
        report = build_report(args)
        output = json.dumps(report, sort_keys=True, indent=2) + "\n"
        if args.output:
            args.output.write_text(output, encoding="utf-8")
        print(output, end="")
        return 0  # completed AUDIT, not clearance; status and booleans are authoritative
    except (OSError, ValueError, KeyError, TypeError) as exc:
        # Deliberately do not leak paths or private values in tool/user output.
        print(json.dumps({"result": "FAIL_AUDIT_INPUT",
                          "error_kind": type(exc).__name__,
                          "training_or_inference_admitted": False}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
