#!/usr/bin/env python3
"""Create-only private follow-up training proposals, optional guarded single-arm run.

DO NOT run concurrently with the original architecture series. Built on the
same frozen owner-authorized data and QAT settings. No automatic background
execution, model publication or touching existing jobs.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path

from experiments.t64_quality.ultra_architecture_sweep import (
    ARMS, BASE_CFG, DEFAULT_AUTH, DEFAULT_QUEUE, PHASES,
    job_specs, run_arm, sha, verify_admission, DEFAULT_ROOT
)
from experiments.t64_quality.run_ultra_architecture_series import finished_successfully
from experiments.t64_quality.t64cs_hybrid import T64CSConfig, footprint_report

ROOT = Path("/Volumes/NVM/Tensor64-Private/working/t64q1/sweeps/architecture_followon_v1_20261012")
NEW = {
    "F1_hybrid_top1_cap15_control": {
        "kv_share_loops": True, "use_engram": True, "use_moe": True,
        "top_k": 1, "route_mode": "per_layer", "capacity_factor": 1.5,
    },
    "F2_hybrid_top1_cap3": {
        "kv_share_loops": True, "use_engram": True, "use_moe": True,
        "top_k": 1, "route_mode": "per_layer", "capacity_factor": 3.0,
    },
    "F3_moe_top2_tied_cap3": {
        "kv_share_loops": True, "use_moe": True, "top_k": 2,
        "route_mode": "per_layer", "capacity_factor": 3.0,
    },
    "F4_moe_top1_tied_cap3": {
        "kv_share_loops": True, "use_moe": True, "top_k": 1,
        "route_mode": "per_layer", "capacity_factor": 3.0,
    },
    "F5_elastic6_train3to6": {
        "kv_share_loops": True, "loops": 6, "train_loops_min": 3,
    },
    "F6_elastic6_inject_train3to6": {
        "kv_share_loops": True, "loops": 6, "train_loops_min": 3,
        "loop_inject": True,
    },
}
# The project targets 3 effective loops at routine decode rates, but can
# optionally use up to 6 loops for difficult questions with longer latency.


def proposed_jobs(queue: dict, phase: str, root: Path):
    if phase not in ("canary", "pilot"):
        raise ValueError("follow-on only supports bounded canary and pilot")
    template = job_specs(queue, phase, root)[0]
    result = []
    for name, override in NEW.items():
        j = json.loads(json.dumps(template))
        cfg = dict(BASE_CFG, **override)
        dest = root / (phase + "_" + name)
        j["name"], j["arch"], j["target_dir"] = name, cfg, str(dest)
        j["argv"][j["argv"].index("--arch") + 1] = json.dumps(cfg, sort_keys=True)
        j["argv"][j["argv"].index("--save-dir") + 1] = str(dest)
        j["status"] = "PROPOSED_NOT_LAUNCHED"
        fp = footprint_report(T64CSConfig(**cfg))
        r = fp["rdram"]
        headroom = (8 * 1024 * 1024 - r["resident_weights_bytes"] -
                    r["kv_bytes_ctx256"] - r["expert_double_buffer_bytes"] -
                    r["core_stream_double_buffer_bytes"])
        j["analytical_hardware_only"] = {
            "n64_256hot_rdram_estimated_headroom_bytes": headroom,
            "native_current_kernel_estimated_tok_s_at_configured_max_loops":
                fp["compute"]["est_tok_s_current_kernels"],
            "estimated_cart_sdram_bytes_not_rom": fp["cart_sdram_bytes"],
            "estimated_engram_sd_bytes": fp["microsd"]["engram_bytes"],
            "expert_drop_capacity_inference": "uncapped",
        }
        j["study_question"] = (
            "Capacity scaling affects training expert drops and compute; "
            "do not assume it changes inference-time routing quality without matched fine-tuning."
            if cfg["use_moe"] else
            "Train elastic depth 3..6; default deployment can operate at 3 loops; "
            "higher loops trade latency for potential quality, not target token rate.")
        result.append(j)
    return result


def require_original_series_complete(original_root: Path = DEFAULT_ROOT) -> None:
    journal = original_root / "series_20261011_v1.jsonl"
    if journal.is_symlink() or not journal.is_file():
        raise RuntimeError("original series journal missing; follow-on cannot overlap")
    # Only an explicit terminal success proves the series released ownership.
    with journal.open("rb") as f:
        events = [line for line in f if line.strip()]
    if not events or json.loads(events[-1])["event"] != "SERIES_COMPLETED":
        raise RuntimeError("original sequential training series still active, halted or incomplete")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--queue", type=Path, default=DEFAULT_QUEUE)
    ap.add_argument("--authorization", type=Path, default=DEFAULT_AUTH)
    ap.add_argument("--root", type=Path, default=ROOT)
    ap.add_argument("--phase", choices=("canary", "pilot"), required=True)
    ap.add_argument("--manifest", type=Path)
    ap.add_argument("--execute-arm", choices=tuple(NEW))
    args = ap.parse_args()
    queue = json.loads(args.queue.read_text())
    jobs = proposed_jobs(queue, args.phase, args.root)
    if args.manifest:
        if args.manifest.exists() or args.manifest.is_symlink():
            raise SystemExit("create-only proposal exists")
        out = {
            "schema": "t64-private-architecture-followon-v1",
            "private_only": True,
            "training_datasets_same_as_original_series": True,
            "queue_sha256": sha(args.queue),
            "owner_authorization_sha256": sha(args.authorization),
            "phase": args.phase, "execution": "NONE",
            "jobs": jobs,
            "requires": [
                "Original sequential series has completed or halted, with no active T64-CS trainer",
                "Verify source checksums and owner-scoped private research authorization",
                "One arm at a time, create-only directory, memory free threshold",
                "Do not promote leaked existing validation scores as generalization evidence",
                "Review router expert-drop, load-balance, QAT and 256-token native memory budgets",
            ]
        }
        with args.manifest.open("x") as f:
            json.dump(out, f, indent=2, sort_keys=True); f.write("\n")
        print("PREPARED_ONLY", len(jobs), args.phase)
    if args.execute_arm:
        require_original_series_complete()
        if args.phase == "pilot" and not finished_successfully(args.root, "canary", args.execute_arm):
            raise RuntimeError("follow-on canary must finish and verify before its pilot")
        verify_admission(args.queue, args.authorization)
        job = next(j for j in jobs if j["name"] == args.execute_arm)
        raise SystemExit(run_arm(job, args.queue, args.root))


if __name__ == "__main__":
    main()
