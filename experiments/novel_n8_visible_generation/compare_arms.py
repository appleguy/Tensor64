#!/usr/bin/env python3
"""Compare a fixed four-arm sparse/dense telemetry x VI on/off experiment."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from n8_receipt import validate_receipt

ARMS = (
    "sparse_display_on",
    "dense_display_on",
    "sparse_display_off",
    "dense_display_off",
)
PIN_GROUPS = (
    "rom", "elf", "model", "tokenizer", "runtime_source", "n2_schedule",
    "n4_policy", "quality_export", "quality_screen", "prompt_set", "park_rom",
)


def compare_manifest(manifest: dict[str, Any], manifest_path: Path) -> dict[str, Any]:
    failures: list[dict[str, str]] = []

    def fail(code: str, detail: str) -> None:
        failures.append({"code": code, "detail": detail})

    if manifest.get("schema") != "n8-visible-generation-pair/v1":
        fail("pair_schema", "unsupported pair-manifest schema")
    pair_id = manifest.get("pair_id")
    arm_specs = manifest.get("arms")
    if not isinstance(pair_id, str) or not pair_id:
        fail("pair_id_missing", "pair_id is required")
    if not isinstance(arm_specs, dict) or set(arm_specs) != set(ARMS):
        fail("pair_arms_missing", "exactly the four declared telemetry/display arms are required")
        arm_specs = arm_specs if isinstance(arm_specs, dict) else {}

    receipts: dict[str, dict[str, Any]] = {}
    summaries: dict[str, dict[str, Any]] = {}
    nonces: set[str] = set()
    for arm in ARMS:
        spec = arm_specs.get(arm)
        if not isinstance(spec, dict):
            fail("arm_spec_missing", f"missing receipt spec for {arm}")
            continue
        receipt_path = Path(str(spec.get("receipt", "")))
        if not receipt_path.is_absolute():
            receipt_path = manifest_path.parent / receipt_path
        try:
            receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
        except Exception as exc:
            fail("arm_receipt_unreadable", f"{arm}: {exc}")
            continue
        run = receipt.get("run", {}) if isinstance(receipt, dict) else {}
        run_id = spec.get("expected_run_id")
        nonce = spec.get("expected_run_nonce")
        if isinstance(nonce, str):
            if nonce in nonces:
                fail("duplicate_arm_nonce", f"run nonce is reused in {arm}")
            nonces.add(nonce)
        summary = validate_receipt(receipt, expected_run_id=run_id, expected_run_nonce=nonce)
        receipts[arm] = receipt
        summaries[arm] = summary
        if summary.get("accepted") is not True:
            fail("arm_receipt_failed", f"{arm}: {', '.join(summary.get('failure_codes', []))}")
        if run.get("arm") != arm:
            fail("arm_label_mismatch", f"manifest arm {arm} does not match receipt run.arm")
        if run.get("pair_id") != pair_id:
            fail("pair_id_mismatch", f"{arm} receipt has a different pair_id")
        config = run.get("configuration", {})
        expected_telemetry, expected_display = arm.split("_display_")
        if config.get("telemetry_mode") != expected_telemetry or config.get("display_mode") != expected_display:
            fail("arm_configuration_mismatch", f"{arm} receipt configuration does not match arm name")

    if len(receipts) == len(ARMS):
        baseline = receipts[ARMS[0]]
        baseline_pins = baseline.get("pins", {})
        baseline_prompt = baseline.get("prompt", {})
        baseline_run = baseline.get("run", {})
        baseline_seed = baseline_run.get("configuration", {}).get("rng_seed")
        baseline_calibration = baseline_run.get("clock", {}).get("calibration")
        for arm in ARMS[1:]:
            receipt = receipts[arm]
            pins = receipt.get("pins", {})
            for group in PIN_GROUPS:
                if pins.get(group) != baseline_pins.get(group):
                    fail("paired_artifact_mismatch", f"{arm} changes pinned {group}; paired arms must use the same integrated artifact")
            if receipt.get("prompt") != baseline_prompt:
                fail("paired_prompt_mismatch", f"{arm} does not use the exact same public prompt")
            run = receipt.get("run", {})
            if run.get("configuration", {}).get("rng_seed") != baseline_seed:
                fail("paired_seed_mismatch", f"{arm} changes the deterministic generation seed")
            if run.get("limits") != baseline_run.get("limits"):
                fail("paired_limits_mismatch", f"{arm} changes the run length or bounded timeout")
            if run.get("clock", {}).get("calibration") != baseline_calibration:
                fail("paired_clock_mismatch", f"{arm} uses a different Count calibration")
            summary = summaries.get(arm, {})
            baseline_summary = summaries.get(ARMS[0], {})
            for field in ("text_transcript_sha256", "token_stream_sha256", "context_trace_sha256"):
                if summary.get("pairing", {}).get(field) != baseline_summary.get("pairing", {}).get(field):
                    fail("paired_trace_mismatch", f"{arm} changes {field}; telemetry/VI toggles must not change model output or eviction state")
            if summary.get("counts", {}).get("committed_text_tokens") != baseline_summary.get("counts", {}).get("committed_text_tokens"):
                fail("paired_count_mismatch", f"{arm} commits a different text-token count")
            if summary.get("counts", {}).get("text_utf8_bytes") != baseline_summary.get("counts", {}).get("text_utf8_bytes"):
                fail("paired_count_mismatch", f"{arm} emits a different UTF-8 byte count")

    def seconds(arm: str, field: str) -> float | None:
        value = summaries.get(arm, {}).get("duration", {}).get(field)
        return float(value) if isinstance(value, (int, float)) else None

    def delta(later: str, earlier: str, field: str) -> dict[str, float | None]:
        a, b = seconds(later, field), seconds(earlier, field)
        change = a - b if a is not None and b is not None else None
        pct = 100.0 * change / b if change is not None and b not in (None, 0.0) else None
        return {"seconds": change, "percent_of_baseline": pct}

    accepted = not failures
    synthetic = any(s.get("synthetic") is True for s in summaries.values())
    return {
        "schema": "n8-visible-generation-pair-summary/v1",
        "pair_id": pair_id,
        "accepted": accepted,
        "classification": "PASS_SYNTHETIC_PAIRING_ONLY" if accepted and synthetic else ("PASS_PHYS_PAIRED_DIAGNOSTIC" if accepted else "FAIL"),
        "failure_codes": sorted({f["code"] for f in failures}),
        "failures": failures,
        "arms": summaries,
        "cost_deltas": {
            "telemetry_dense_minus_sparse_display_on_generation_s": delta("dense_display_on", "sparse_display_on", "generation_seconds"),
            "telemetry_dense_minus_sparse_display_off_generation_s": delta("dense_display_off", "sparse_display_off", "generation_seconds"),
            "VI_sparse_display_on_minus_off_generation_s": delta("sparse_display_on", "sparse_display_off", "generation_seconds"),
            "VI_dense_display_on_minus_off_generation_s": delta("dense_display_on", "dense_display_off", "generation_seconds"),
            "full_prompt_to_output_dense_minus_sparse_display_on_s": delta("dense_display_on", "sparse_display_on", "prompt_to_final_output_seconds"),
        },
        "claim_limits": [
            "The paired comparison estimates instrumentation and VI/display costs only for the pinned artifact, prompt, state policy, seed, and run conditions.",
            "Control arms with display disabled are not visible-generation acceptance runs.",
            "Quality acceptance still comes from the pinned active quality screen on this same model export.",
            "All results remain UNCLEAN and retain their residual list.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pair_manifest", type=Path)
    parser.add_argument("--summary", type=Path)
    args = parser.parse_args(argv)
    try:
        manifest = json.loads(args.pair_manifest.read_text(encoding="utf-8"))
        summary = compare_manifest(manifest, args.pair_manifest.resolve())
    except Exception as exc:
        print(json.dumps({"accepted": False, "classification": "FAIL", "failure_codes": ["pair_manifest_error"], "detail": str(exc)}, indent=2))
        return 2
    rendered = json.dumps(summary, indent=2, sort_keys=True)
    print(rendered)
    if args.summary:
        args.summary.write_text(rendered + "\n", encoding="utf-8")
    return 0 if summary["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
