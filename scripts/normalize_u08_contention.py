#!/usr/bin/env python3
"""Normalize physical N64 contention captures and fit pairwise contention policies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from tensor64_codesign.calibration import summarize_contention_evidence
from tensor64_codesign.evidence import ingest_capture_bundle
from tensor64_codesign.manifests import load_json


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROFILE = ROOT / "codesign/configs/hardware/physical-safe-template.json"
DEFAULT_NORMALIZED_OUTPUT = ROOT / "eval_outputs/u08b-cpu-pi-contention-normalized.jsonl"
DEFAULT_POLICY_OUTPUT = ROOT / "eval_outputs/u08b-cpu-pi-contention-policy.json"


def normalize_and_fit_contention(
    capture_dir: Path | str,
    *,
    profile_path: Path | str = DEFAULT_PROFILE,
    normalized_output: Path | str = DEFAULT_NORMALIZED_OUTPUT,
    policy_output: Path | str = DEFAULT_POLICY_OUTPUT,
) -> dict[str, any]:
    capture_path = Path(capture_dir).resolve()
    telemetry_path = capture_path / "telemetry.txt"
    metadata_path = capture_path / "metadata.json"

    if not telemetry_path.is_file():
        raise FileNotFoundError(f"telemetry file not found: {telemetry_path}")
    if not metadata_path.is_file():
        raise FileNotFoundError(f"metadata file not found: {metadata_path}")

    normalized_out = Path(normalized_output).resolve()
    policy_out = Path(policy_output).resolve()

    records = ingest_capture_bundle(
        telemetry_path=telemetry_path,
        profile_path=profile_path,
        source_kind="physical",
        capture_state="complete",
        metadata_path=metadata_path,
        output_path=normalized_out,
    )

    summary = summarize_contention_evidence(records)
    pair_models = summary.get("scheduler_pair_models", {})

    policy_artifact = {
        "artifact_kind": "tensor64_contention_policy_fit",
        "capture_dir": str(capture_path),
        "total_records": len(records),
        "scheduler_pair_models": pair_models,
        "summary": {
            "status": summary.get("status"),
            "rdram_levels_count": len(summary.get("rdram_cpu_sp_levels", [])),
            "pi_sp_levels_count": len(summary.get("pi_sp_levels", [])),
            "cpu_pi_levels_count": len(summary.get("cpu_pi_levels", [])),
            "cpu_rsp_present": summary.get("cpu_rsp") is not None,
        },
    }

    policy_out.parent.mkdir(parents=True, exist_ok=True)
    policy_out.write_text(
        json.dumps(policy_artifact, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    return policy_artifact


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture-dir",
        required=True,
        type=Path,
        help="path to physical capture directory containing telemetry.txt and metadata.json",
    )
    parser.add_argument(
        "--profile-manifest",
        type=Path,
        default=DEFAULT_PROFILE,
        help="hardware profile template manifest",
    )
    parser.add_argument(
        "--normalized-output",
        type=Path,
        default=DEFAULT_NORMALIZED_OUTPUT,
        help="path for normalized measurements .jsonl output",
    )
    parser.add_argument(
        "--policy-output",
        type=Path,
        default=DEFAULT_POLICY_OUTPUT,
        help="path for fitted contention policy .json output",
    )
    args = parser.parse_args(argv)

    artifact = normalize_and_fit_contention(
        args.capture_dir,
        profile_path=args.profile_manifest,
        normalized_output=args.normalized_output,
        policy_output=args.policy_output,
    )

    pairs = artifact["scheduler_pair_models"].get("pairs", {})
    cpu_pi = pairs.get("cpu|pi_dma", {})
    pi_sp = pairs.get("pi_dma|sp_dma", {})
    cpu_sp = pairs.get("cpu|sp_dma", {})

    print(json.dumps({
        "status": artifact["scheduler_pair_models"].get("status"),
        "total_records": artifact["total_records"],
        "cpu|pi_dma": {
            "policy": cpu_pi.get("policy"),
            "evidence_status": cpu_pi.get("evidence_status"),
            "duration_multiplier_estimate": cpu_pi.get("duration_multiplier_estimate"),
            "duration_multiplier_upper": cpu_pi.get("duration_multiplier_upper"),
            "max_overlap_fraction_of_shorter": cpu_pi.get("max_overlap_fraction_of_shorter"),
            "min_overlap_fraction_of_shorter": cpu_pi.get("min_overlap_fraction_of_shorter"),
        },
        "pi_dma|sp_dma": {
            "policy": pi_sp.get("policy"),
            "evidence_status": pi_sp.get("evidence_status"),
            "duration_multiplier_estimate": pi_sp.get("duration_multiplier_estimate"),
        },
        "cpu|sp_dma": {
            "policy": cpu_sp.get("policy"),
            "evidence_status": cpu_sp.get("evidence_status"),
        },
        "normalized_output": str(args.normalized_output),
        "policy_output": str(args.policy_output),
    }, indent=2, sort_keys=True))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
