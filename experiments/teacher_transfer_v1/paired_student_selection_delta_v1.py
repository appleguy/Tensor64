#!/usr/bin/env python3
"""Reproduce a paired CE-vs-KD Stage A BPB decision from immutable per-doc scores.

CPU-only, read-only source inputs. Not a teacher-shard or production-train clearance.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import random


def load_arm(path: Path, arm: str, expected_sha: str | None = None):
    blob = path.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    if expected_sha is not None and sha != expected_sha:
        raise ValueError(f"{arm}: input SHA256 mismatch")
    doc = json.loads(blob)
    if doc.get("arm") != arm or not isinstance(doc.get("documents"), list):
        raise ValueError(f"{arm}: wrong arm or missing documents")
    rows = doc["documents"]
    if not rows:
        raise ValueError(f"{arm}: empty documents")
    keys = set()
    for row in rows:
        key = row.get("item_key_sha256")
        if not isinstance(key, str) or len(key) != 64 or key in keys:
            raise ValueError(f"{arm}: invalid or repeated document key")
        keys.add(key)
        if type(row.get("bytes")) is not int or row["bytes"] <= 0:
            raise ValueError(f"{arm}: invalid byte count")
        if type(row.get("tokens")) is not int or row["tokens"] <= 0:
            raise ValueError(f"{arm}: invalid token count")
        nll = row.get("nll_nats")
        if not isinstance(nll, (int, float)) or not math.isfinite(nll) or nll < 0:
            raise ValueError(f"{arm}: invalid NLL")
    measured = math.fsum(r["nll_nats"] for r in rows) / (
        math.fsum(r["bytes"] for r in rows) * math.log(2))
    if abs(measured - doc.get("bits_per_byte", float("nan"))) > 1e-8:
        raise ValueError(f"{arm}: aggregate BPB does not reconstruct from rows")
    return doc, rows, sha


def analyze(ce, kd, replicates: int = 10000, seed: int = 20261101):
    ce_doc, ce_rows, ce_sha = ce
    kd_doc, kd_rows, kd_sha = kd
    if len(ce_rows) != len(kd_rows):
        raise ValueError("CE/KD document count mismatch")
    for field in ("panel_manifest_sha256", "tokenizer_sha256", "policy"):
        if ce_doc.get(field) != kd_doc.get(field):
            raise ValueError(f"CE/KD {field} mismatch")
    if len({r["item_key_sha256"] for r in ce_rows}) != len(ce_rows):
        raise ValueError("CE duplicate document identity")
    aligned = []
    for c, k in zip(ce_rows, kd_rows):
        if any(c[x] != k[x] for x in ("item_key_sha256", "bytes", "tokens")):
            raise ValueError("CE/KD per-document identity/byte/token mismatch")
        aligned.append((c["bytes"], k["nll_nats"] - c["nll_nats"]))
    bytes_total = sum(row[0] for row in aligned)
    ce_bpb, kd_bpb = ce_doc["bits_per_byte"], kd_doc["bits_per_byte"]
    delta = math.fsum(row[1] for row in aligned) / (bytes_total * math.log(2))
    if abs(delta - (kd_bpb - ce_bpb)) > 1e-8:
        raise ValueError("paired delta does not equal aggregate delta")
    if replicates < 100 or replicates > 100000:
        raise ValueError("replicates must be within [100, 100000]")
    rng = random.Random(seed)
    n = len(aligned)
    distribution = []
    for _ in range(replicates):
        bsum = 0
        dsum = 0.0
        for _ in range(n):
            b, d = aligned[rng.randrange(n)]
            bsum += b
            dsum += d
        distribution.append(dsum / (bsum * math.log(2)))
    distribution.sort()
    lower = distribution[int(0.025 * (replicates - 1))]
    upper = distribution[int(0.975 * (replicates - 1))]
    threshold = -0.005
    return {
        "schema": "tensor64-sco339-independent-paired-selection-bpb-decision-v1",
        "scope": "HOST_REAL_GPU_STAGE_A_SELECTION_ONLY_UNCLEAN",
        "selection_only_not_stage_b_or_lockbox": True,
        "not_a_teacher_quality_or_student_training_approval": True,
        "raw_scores_are_private": True,
        "source_hashes": {"CE": ce_sha, "KD": kd_sha},
        "panel_manifest_sha256": ce_doc["panel_manifest_sha256"],
        "tokenizer_sha256": ce_doc["tokenizer_sha256"],
        "checkpoints_sha256": {
            "CE": ce_doc.get("checkpoint_sha256"),
            "KD": kd_doc.get("checkpoint_sha256"),
        },
        "documents": n,
        "bytes": bytes_total,
        "tokens": sum(r["tokens"] for r in ce_rows),
        "CE_bits_per_byte": ce_bpb,
        "KD_bits_per_byte": kd_bpb,
        "KD_minus_CE_bits_per_byte": delta,
        "KD_better_docs": sum(d < 0 for _, d in aligned),
        "CE_better_docs": sum(d > 0 for _, d in aligned),
        "tied_docs": sum(d == 0 for _, d in aligned),
        "paired_document_bootstrap": {
            "resamples": replicates,
            "seed": seed,
            "method": "uniform paired document resampling with replacement; recompute total delta NLL / total UTF8 bytes / ln(2)",
            "KD_minus_CE_95pct_percentile": [lower, upper],
            "fraction_resamples_KD_better": sum(x < 0 for x in distribution) / replicates,
            "fraction_resamples_meet_minus_0p005_gate": sum(x <= threshold for x in distribution) / replicates,
        },
        "SCO339_criteria": {"KD_minus_CE_max_bits_per_byte": threshold,
                           "observed_gate_pass": delta <= threshold},
        "limits": [
            "Historical 178 train/4 validation hits and 297 train/2 selection exclusions remain UNCLEAN.",
            "Semantic and all-turn training/eval disjointness not proven.",
            "Paired bootstrap measures selection-panel uncertainty, not causal effect or student text quality.",
            "No source teacher logits or target shards consumed in this offline comparison.",
        ],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ce", type=Path, required=True)
    ap.add_argument("--kd", type=Path, required=True)
    ap.add_argument("--expect-ce-sha")
    ap.add_argument("--expect-kd-sha")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resamples", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261101)
    args = ap.parse_args()
    result = analyze(load_arm(args.ce, "CE", args.expect_ce_sha),
                     load_arm(args.kd, "KD", args.expect_kd_sha),
                     args.resamples, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        raise FileExistsError("immutable receipt destination already exists")
    with args.out.open("x", encoding="utf-8") as f:
        json.dump(result, f, sort_keys=True, indent=2, allow_nan=False)
        f.write("\n")
    print(json.dumps({k: result[k] for k in (
        "documents", "bytes", "CE_bits_per_byte", "KD_bits_per_byte",
        "KD_minus_CE_bits_per_byte", "paired_document_bootstrap", "SCO339_criteria")}, indent=2))


if __name__ == "__main__":
    main()
