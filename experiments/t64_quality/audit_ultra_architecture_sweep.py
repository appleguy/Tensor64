#!/usr/bin/env python3
"""Read-only verification and honest comparison of private Ultra architecture sweep.

No checkpoint loading or training-data decoding. Checks receipts and frozen persona
copies, statuses, configuration matching, and estimated N64 budgets. Legacy
validation contains known leaks and is NOT gold-quality model selection evidence.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

from experiments.t64_quality.ultra_architecture_sweep import (
    ARMS, BASE_CFG, DEFAULT_QUEUE, DEFAULT_ROOT, PHASES, job_specs, sha
)

MiB = 1024 * 1024
ROM_LIMIT = 64 * MiB
RDRAM_LIMIT = 8 * MiB
MATCHED_KEYS = (
    "data_dir", "tokenizer", "mix", "seed", "lr", "min_lr_frac",
    "warmup", "weight_decay", "engram_lr_mult", "aux_coef",
    "persona_pairs", "qat_start_frac", "grad_accum", "steps",
    "batch_size", "seq_len",
)
KNOWN_HOLDOUT = (
    "legacy TinyStories has verified train-validation duplicates; "
    "legacy instruct includes exact/partial overlaps; "
    "FineWeb source-family independence not proved. "
    "Scores are exploratory; not clean heldout or proof of superiority."
)


def one_record(directory: Path, spec: dict, phase: str, queue_hash: str,
               persona_hash: str, *, verify_checkpoint_hash: bool = False) -> dict:
    arm = spec["name"]
    p = directory / (phase + "_" + arm)
    row = {
        "name": arm, "phase": phase, "state": "NOT_STARTED", "status": None,
        "verified": False, "issues": [], "train_tokens": None, "steps": None,
        "training_tok_s": None, "fineweb_nll_exploratory": None,
        "tinystories_nll_contaminated": None, "instruct_nll_contaminated": None,
        "expert_assignment_drop_fraction_train": None,
        "engram_gate_mean": None, "router_balance": None,
        "estimated_n64_hardware": None,
    }
    if not p.exists():
        return row
    row["state"] = "INCOMPLETE"
    if p.is_symlink():
        row["issues"].append("symlink output directory prohibited")
        return row
    receipt_path, meta_path, prog_path = (p / f for f in (
        "training_launch_receipt.json", "run_meta.json", "progress.json"))
    if not receipt_path.is_file():
        row["issues"].append("launch receipt missing")
        return row
    receipt = json.loads(receipt_path.read_text())
    status = receipt.get("status")
    row["status"] = status
    if receipt.get("source_queue_sha256") != queue_hash:
        row["issues"].append("queue checksum mismatch")
    if receipt.get("frozen_persona_sha256") != persona_hash:
        row["issues"].append("legacy persona checksum mismatch")
    if receipt.get("private_only") is not True:
        row["issues"].append("run not marked private")
    copy = p / "train_persona.bin"
    if not copy.is_file() or copy.is_symlink() or sha(copy) != persona_hash:
        row["issues"].append("frozen persona bytes differ")
    if receipt.get("job", {}).get("arch") != spec["arch"]:
        row["issues"].append("launched architecture differs from matched spec")
    if receipt.get("job", {}).get("phase") != phase:
        row["issues"].append("launched phase mismatch")
    if not meta_path.is_file() or not prog_path.is_file():
        row["issues"].append("run metadata or latest progress missing")
        return row
    meta, progress = json.loads(meta_path.read_text()), json.loads(prog_path.read_text())
    cfg = meta.get("arch_config", {})
    for k, v in spec["arch"].items():
        if cfg.get(k) != v:
            row["issues"].append("active architecture mismatch: " + k)
    args = meta.get("args", {})
    for flag in MATCHED_KEYS:
        if "--" + flag.replace("_", "-") in spec["argv"]:
            argv = spec["argv"]
            expected = argv[argv.index("--" + flag.replace("_", "-")) + 1]
            if args.get(flag) != expected:
                row["issues"].append("trainer argument mismatch: " + flag)
    row["steps"] = progress.get("step")
    row["train_tokens"] = progress.get("tokens_seen")
    row["training_tok_s"] = progress.get("tok_s")
    row["fineweb_nll_exploratory"] = progress.get("val_nll_fineweb")
    row["tinystories_nll_contaminated"] = progress.get("val_nll_tinystories")
    row["instruct_nll_contaminated"] = progress.get("val_nll_instruct")
    row["expert_assignment_drop_fraction_train"] = progress.get("expert_drop_frac")
    row["router_balance"] = progress.get("router_balance")
    row["engram_gate_mean"] = progress.get("engram_gate_mean")
    fp = meta.get("footprint", {})
    r = fp.get("rdram", {})
    if r:
        used = (r["resident_weights_bytes"] + r["kv_bytes_ctx256"] +
                r["expert_double_buffer_bytes"] +
                r["core_stream_double_buffer_bytes"])
        cart = fp["cart_sdram_bytes"]
        micro = fp["microsd"]["engram_bytes"]
        row["estimated_n64_hardware"] = {
            "modeled_rdram_components_bytes": used,
            "rdram_headroom_before_runtime_stack_buffers_bytes": RDRAM_LIMIT - used,
            "rdram_component_fit_only": used <= RDRAM_LIMIT,
            "modeled_cart_sdram_bytes": cart,
            "sc64_sdram_64MiB_budget_fit_only": cart <= ROM_LIMIT,
            "microsd_engram_bytes": micro,
            "modeled_pi_bytes_per_token": fp["pi_stream"]["bytes_per_token"],
            "modeled_token_per_second_current_kernels": fp["compute"]["est_tok_s_current_kernels"],
            "native_n64_measurement": False,
            "comment": "ROM cartridge 64MiB is separate from SC64 SDRAM; modelled cart_sdram is NOT proven ROM size.",
        }
    if status == "FINISHED_EXIT_0" and receipt.get("exit_code") == 0:
        if not isinstance(row["fineweb_nll_exploratory"], (int, float)) or not math.isfinite(row["fineweb_nll_exploratory"]):
            row["issues"].append("nonfinite or missing FineWeb validation metric")
        if not isinstance(row["training_tok_s"], (int, float)) or not math.isfinite(row["training_tok_s"]) or row["training_tok_s"] <= 0:
            row["issues"].append("invalid training throughput")
        if row["steps"] != PHASES[phase]["steps"] or row["train_tokens"] != spec["training_tokens"]:
            row["issues"].append("unexpected final steps/tokens")
        if progress.get("qat") is not True:
            row["issues"].append("QAT not active at final step")
        for filename in ("final.pt", "latest.pt"):
            ck = p / filename
            if not ck.is_file() or ck.is_symlink() or not receipt.get(filename + "_sha256"):
                row["issues"].append("no final checkpoint or receipt hash: " + filename)
            elif verify_checkpoint_hash and sha(ck) != receipt[filename + "_sha256"]:
                row["issues"].append("checkpoint hash mismatch: " + filename)
        if not row["issues"]:
            row["state"], row["verified"] = "COMPLETED", True
    elif status and status.startswith("FINISHED_EXIT_"):
        row["issues"].append("training failed with " + status)
        row["state"] = "FAILED"
    return row


def snapshot(root: Path, queue_file: Path, *, checkpoint_hash: bool = False) -> dict:
    if root.is_symlink():
        raise RuntimeError("private sweep root symlink")
    queue = json.loads(queue_file.read_text())
    records = []
    for phase in ("canary", "pilot"):
        for spec in job_specs(queue, phase, root):
            records.append(one_record(root, spec, phase, sha(queue_file),
                                      queue["reference_persona_bin"]["sha256"],
                                      verify_checkpoint_hash=checkpoint_hash))
    pairs = []
    for first, second, label in (
        ("A1_recur3_unshared", "A2_recur3_shared", "shared-KV only"),
        ("A2_recur3_shared", "R5_recur5_shared", "3 vs 5 recurrent passes"),
        ("R5_recur5_shared", "R6_recur6_shared", "5 vs 6 recurrent passes"),
    ):
        l = next((a for a in records if a["phase"] == "pilot" and a["name"] == first), None)
        r = next((a for a in records if a["phase"] == "pilot" and a["name"] == second), None)
        if l and r and l["verified"] and r["verified"]:
            pairs.append({
                "contrast": label, "a": first, "b": second,
                "exploratory_fineweb_nll_delta_b_minus_a":
                    round(r["fineweb_nll_exploratory"] - l["fineweb_nll_exploratory"], 5),
                "training_rate_ratio_b_over_a":
                    round(r["training_tok_s"] / max(1, l["training_tok_s"]), 4),
                "validation_independent": False,
                "caution": "Computational FLOPs differ for deeper recurrence; token budgets match, not compute.",
            })
    return {
        "schema": "t64-private-arch-sweep-audit-v1",
        "frozen_queue_sha256": sha(queue_file),
        "checkpoint_hashes_recomputed": checkpoint_hash,
        "training_source_scope": "PERSONAL_PRIVATE_RESEARCH_ONLY",
        "release_authorized": False,
        "number_completed_canaries": sum(r["verified"] for r in records if r["phase"] == "canary"),
        "number_completed_pilots": sum(r["verified"] for r in records if r["phase"] == "pilot"),
        "number_failed_or_invalid": sum(r["state"] == "FAILED" or bool(r["issues"]) for r in records),
        "records": records, "paired_pilot_contrasts": pairs,
        "validation_warning": KNOWN_HOLDOUT,
        "quality_winner_certified": False,
        "N64_decode_speed_measured_by_this_audit": False,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    ap.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--hash-checkpoints", action="store_true")
    args = ap.parse_args()
    result = snapshot(args.root, args.queue, checkpoint_hash=args.hash_checkpoints)
    if args.output:
        if args.output.exists() or args.output.is_symlink():
            raise SystemExit("create-only audit output exists")
        with args.output.open("x") as f:
            json.dump(result, f, indent=2, sort_keys=True); f.write("\n")
    for r in result["records"]:
        if r["state"] != "NOT_STARTED":
            print(r["phase"], r["name"], r["state"], r["steps"], r["fineweb_nll_exploratory"],
                  r["issues"], flush=True)
    print("completed", result["number_completed_canaries"], "canaries,",
          result["number_completed_pilots"], "pilots; quality not certified.")
    if result["number_failed_or_invalid"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
