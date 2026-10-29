#!/usr/bin/env python3
"""HOST integrity/accounting audit of saved N5 results; no model execution."""
import datetime
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest_path = ROOT / "artifact_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for row in manifest["files"]:
        path = ROOT / row["path"]
        assert path.is_relative_to(ROOT), row["path"]
        assert path.stat().st_size == row["bytes"], row["path"]
        assert sha(path) == row["sha256"], row["path"]
    sources = json.loads((ROOT / "evidence/source_manifest.json").read_text())
    for row in sources["sources"]:
        assert sha(Path(row["path"])) == row["sha256"], row["path"]
    results = json.loads((ROOT / "results_n4/results.json").read_text())
    for path, expected in results["source_pins"].items():
        assert sha(Path(path)) == expected, path
    assert results["target_acceptance_measured"] is False
    assert len(results["cases"]) == results["comparisons"] == 76
    assert results["negative_controls"]["wrong_bank_rejected"]
    assert results["negative_controls"]["premature_expert_rejected"]
    counts = {}
    route_checks = 0
    prefix_checks = 0
    for case in results["cases"]:
        width = case["width"]
        counts[width] = counts.get(width, 0) + 1
        prefix_checks += width
        measured = case["candidate_and_repair"]
        total = sum(measured["traffic"].values())
        outputs = case["committed_outputs"]
        assert total == measured["total_bytes"]
        assert outputs == case["accepted_prefix"] + case["correction_tokens"]
        assert case["bonus_tokens"] == 0 and outputs > 0
        assert measured["input_rows"] == width + case["correction_tokens"]
        assert total / outputs == case["bytes_per_committed_output"]
        assert total / case["serial_total_bytes"] == case["traffic_ratio_to_serial"]
        expected = "REJECT" if total >= case["serial_total_bytes"] else "BYTE_ONLY_SURVIVOR"
        assert case["byte_policy_verdict"] == expected
        assert case["finite_state_exact"] is True
        if width == 1 and case["first_rejection"] is None:
            assert total == case["serial_total_bytes"]
        for event in measured["events"]:
            if event["kind"] == "expert":
                assert event["route_ready_ordinal"] < event["ordinal"]
                assert event["physical_deadline_met"] is None
                route_checks += 1
    assert counts == {1: 8, 2: 12, 4: 20, 8: 36}
    # Parse both published schemas; semantic trace checks above are independent
    # accounting checks, not a claim of full JSON Schema validation.
    for name in ("trace.schema.json", "n4_trace.schema.json"):
        schema = json.loads((ROOT / name).read_text())
        assert schema["type"] == "object" and schema["required"]
    receipt = dict(
        evidence="HOST", accounting_evidence="SIM", data_status="UNCLEAN",
        timestamp_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        command=[sys.executable, "verify_delivery.py"], cwd=str(ROOT),
        verified_artifact_files=len(manifest["files"]),
        manifest_sha256=sha(manifest_path), canonical_source_pins=len(sources["sources"]),
        n4_source_pins=len(results["source_pins"]), cases=76,
        candidate_prefix_comparisons_in_saved_run=prefix_checks,
        checked_expert_route_events=route_checks, cases_by_width=counts,
        negative_controls=results["negative_controls"],
        result="PASS", model_execution_repeated=False, target_acceptance_measured=False,
        schema_check="JSON parse only; no full JSON Schema validator available",
        residuals=results["residuals"],
        does_not_show="No new model run, target acceptance, physical traffic, timing or N64 fit.",
    )
    (ROOT / "evidence/recovery_verification.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({k: receipt[k] for k in (
        "evidence", "result", "verified_artifact_files", "cases",
        "checked_expert_route_events", "model_execution_repeated")}))


if __name__ == "__main__":
    main()
