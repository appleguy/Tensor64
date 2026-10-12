#!/usr/bin/env python3
"""Fail-closed source lineage/rights audit for frozen matched-KV training inputs.

No legal opinion or automatic training approval. No source downloading or data writes.
Use --create-ledger only to generate a PENDING template, never an approval.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

from experiments.t64_quality.prepare_matched_kv_runs import sha

SCHEMA = "t64-kv-source-rights-ledger-v1"
SOURCE_MAP = {
    "fineweb": {
        "dataset": "HuggingFaceFW/fineweb-edu", "config": "sample-10BT",
        "training_files": ["train_fineweb.bin"], "validation_files": ["val_fineweb.bin"],
        "dataset_card": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu",
        "metadata_license": "odc-by", "card_text_license": "ODC-By v1.0; Common Crawl terms apply",
        "lineage": "tokenizer_data.py train stream skips first 60000 source records; validation skips first 50000 and stops on token target",
        "issues": ["underlying web-page copyright/Terms of Use not adjudicated",
                   "source URLs, original crawl revisions and record-level attribution not retained",
                   "document-level dedup, safety, takedown and PII checks not proven"],
    },
    "tinystories": {
        "dataset": "roneneldan/TinyStories", "config": "default",
        "training_files": ["train_tinystories.bin"], "validation_files": ["val_tinystories.bin"],
        "dataset_card": "https://huggingface.co/datasets/roneneldan/TinyStories",
        "metadata_license": "cdla-sharing-1.0", "card_text_license": "not independently established by this audit",
        "lineage": "tokenizer_data.py train split skips first 30000 stories, validation uses HF validation split",
        "issues": ["dataset commit/content revision not pinned at acquisition",
                   "data licensing and synthetic-origin permissions not independently signed off",
                   "record-level provenance, safety, PII and near-duplicate split audit absent"],
    },
    "instruct": {
        "dataset": "yahma/alpaca-cleaned", "config": "default",
        "training_files": ["train_instruct.bin"], "validation_files": ["val_instruct.bin"],
        "dataset_card": "https://huggingface.co/datasets/yahma/alpaca-cleaned",
        "metadata_license": "cc-by-4.0", "card_text_license": "CC BY-NC 4.0",
        "lineage": "build_filtered_instruct.py: 45000 train rows and remaining val rows, filtering refusal patterns; cycles retained train entries to target size",
        "issues": ["MAJOR: metadata CC BY 4.0 conflicts with explicit card-body CC BY-NC 4.0",
                   "model-generated source lineage/usage restrictions and original contributor permissions unresolved",
                   "HF sampled PII scan reports potentially identifying emails in 0.1 percent of rows",
                   "source revision and per-example filtered row IDs not pinned; train corpus cycles source entries"],
    },
    "retro_synthetic": {
        "dataset": "Tensor64/training_material/synthesize_retro_persona.py", "config": "retro_persona_10000",
        "training_files": ["train_persona.bin"], "validation_files": [],
        "dataset_card": None, "metadata_license": "original synthetic, subject to evidence review",
        "card_text_license": "not applicable",
        "lineage": "existing completed recurrent-only baseline generated train_persona.bin separately; A1/A2 must copy exact pinned bytes, never regenerate; independent of Ultra SFT Stage-00",
        "issues": ["source technical claims unverified at full scale; original generator has known game-version factual error",
                   "historical corpus auditor reports only 19 seed Q&A answers and 99.1 percent exact duplicate pairs",
                   "insufficient distinct content; permission to train each external source influence not approved"],
    },
}


def build(queue: dict) -> dict:
    pin = queue["source_data_pins"]
    records = []
    for sid, spec in SOURCE_MAP.items():
        related = {}
        for name in spec["training_files"] + spec["validation_files"]:
            datum = (queue["reference_persona_bin"] if sid == "retro_synthetic"
                     else pin[name])
            related[name] = {"sha256": datum["sha256"], "bytes": datum["bytes"]}
        records.append({
            "source_id": sid, **spec, "pinned_binary_artifacts": related,
            "dataset_revision_at_acquisition": None,
            "raw_artifact_ids_and_sha256": [],
            "per_record_provenance_manifest": None,
            "chain_of_title_review": "PENDING",
            "license_compatibility_review": "PENDING",
            "pii_and_takedown_review": "PENDING",
            "split_integrity_review": "PENDING",
            "attribution_implementation": "PENDING",
            "human_rights_reviewer": None,
            "human_review_timestamp": None,
            "training_use_authorized": False,
        })
    return {
        "schema": SCHEMA, "queue_sha256": None,  # filled by command, never self-approved
        "purpose": "training source admissibility research; does not confer authorization",
        "source_records": records,
        "review_state": "BLOCKED_PENDING_INDEPENDENT_RIGHTS_REVIEW",
        "owner_training_approval": False,
    }


def validate(queue_path: Path, ledger_path: Path) -> dict:
    q = json.loads(queue_path.read_text(encoding="utf8"))
    ledger = json.loads(ledger_path.read_text(encoding="utf8"))
    failures = []
    if ledger.get("schema") != SCHEMA:
        failures.append("unknown ledger schema")
    if ledger.get("queue_sha256") != sha(queue_path):
        failures.append("ledger is not bound to current queue bytes")
    records = ledger.get("source_records", [])
    names = [s.get("source_id") for s in records]
    if names != list(SOURCE_MAP):
        failures.append("missing, extra or reordered source families")
    unresolved = []
    for rec in records:
        sid = rec.get("source_id")
        if sid not in SOURCE_MAP:
            continue
        expected = SOURCE_MAP[sid]
        for key in ("dataset", "config", "training_files", "validation_files",
                    "dataset_card", "metadata_license", "card_text_license",
                    "lineage", "issues"):
            if rec.get(key) != expected[key]:
                failures.append(f"{sid}: source evidence metadata changed; new reviewed ledger revision required ({key})")
        for fname in expected["training_files"] + expected["validation_files"]:
            ref = q["reference_persona_bin"] if sid == "retro_synthetic" else q["source_data_pins"].get(fname, {})
            artifact = rec.get("pinned_binary_artifacts", {}).get(fname, {})
            if artifact.get("sha256") != ref.get("sha256") or artifact.get("bytes") != ref.get("bytes"):
                failures.append(f"{sid}: incorrect frozen artifact pin {fname}")
        gates = ("chain_of_title_review", "license_compatibility_review",
                 "pii_and_takedown_review", "split_integrity_review", "attribution_implementation")
        missing = [g for g in gates if rec.get(g) != "APPROVED"]
        if not rec.get("dataset_revision_at_acquisition"):
            missing.append("dataset_revision_at_acquisition")
        if not rec.get("raw_artifact_ids_and_sha256"):
            missing.append("raw_artifact_ids_and_sha256")
        if not rec.get("per_record_provenance_manifest"):
            missing.append("per_record_provenance_manifest")
        if not rec.get("human_rights_reviewer") or not rec.get("human_review_timestamp"):
            missing.append("identifiable independent reviewer/timestamp")
        if not rec.get("training_use_authorized"):
            missing.append("training_use_authorized")
        if missing:
            unresolved.append({"source_id": sid, "missing": missing})
    if ledger.get("owner_training_approval") is not True:
        unresolved.append({"source_id": "owner_prelaunch", "missing": ["owner_training_approval"]})
    if ledger.get("review_state") != "INDEPENDENTLY_REVIEWED":
        unresolved.append({"source_id": "ledger_state", "missing": ["review_state"]})
    return {
        "schema": "t64-kv-source-rights-audit-v1",
        "source_count": len(records), "input_binding_valid": not failures,
        "errors": failures, "unresolved": unresolved,
        "training_rights_ready": not failures and not unresolved,
        "launch_authorized": False,  # never auto-admit from editable metadata
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--queue", required=True, type=Path)
    p.add_argument("--ledger", required=True, type=Path)
    p.add_argument("--create-ledger", action="store_true")
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    if a.create_ledger:
        if a.ledger.exists():
            raise SystemExit("create-only rights ledger exists")
        d = build(json.loads(a.queue.read_text(encoding="utf8")))
        d["queue_sha256"] = sha(a.queue)
        with a.ledger.open("x") as f:
            json.dump(d, f, sort_keys=True, indent=2); f.write("\n")
        print("CREATED_PENDING_LEDGER", len(d["source_records"]))
        return
    audit = validate(a.queue, a.ledger)
    if a.output:
        if a.output.exists():
            raise SystemExit("create-only rights audit output exists")
        with a.output.open("x") as f:
            json.dump(audit, f, sort_keys=True, indent=2); f.write("\n")
    print("INPUT_PINS_OK" if audit["input_binding_valid"] else "INPUT_PINS_FAIL",
          "RIGHTS_READY" if audit["training_rights_ready"] else "RIGHTS_BLOCKED",
          "unresolved", len(audit["unresolved"]))
    if audit["errors"]:
        print(*audit["errors"], sep="\n", file=sys.stderr)
    raise SystemExit(0 if audit["training_rights_ready"] else 2)


if __name__ == "__main__":
    main()
