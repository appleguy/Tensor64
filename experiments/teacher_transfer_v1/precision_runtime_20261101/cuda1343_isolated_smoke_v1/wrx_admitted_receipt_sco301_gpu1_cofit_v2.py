"""Portable producer for the SCO-301 WRX admitted-launch receipt.

This module is called by the task-local Windows sequence supervisor only after
its fresh admission succeeds and its canonical lease write/readback succeeds.
It contains no host probes or GPU operations, so the schema can be exercised
with synthetic CPU fixtures.
"""
from __future__ import annotations

import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA = "tensor64-wrx-admitted-launch-v1"
SCHEMA_VERSION = 1
ISSUE_ID = "SCO-301"
POLICY_SHA256 = "ccdc3c8837a2414bb3498795bd47cb4a72b9c7429744a6e27abb4b06375c6105"
EVENT_RECORD_EXCLUSIONS = [1284608, 1284691, 1284957]
EVENT_EXCLUSION_AUTHORITY = "3b98c8d6-6f2b-41ed-aaab-4c84de4db8a6"
GPU_UUID_BY_INDEX = {
    0: "GPU-2032d9d2-0a99-8395-db50-f6351549c1e2",
    1: "GPU-655783b2-ecf5-9409-0ab4-78cc648dbad9",
}
CAPTURE_NAME = "WRX_ADMISSION_CAPTURE.json"
RECEIPT_NAME = "WRX_ADMITTED_LAUNCH.json"


def _utc(value: str, field: str) -> datetime:
    if not isinstance(value, str):
        raise ValueError(f"{field} must be an ISO UTC timestamp")
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        raise ValueError(f"{field} must include a UTC offset")
    return parsed.astimezone(timezone.utc)


def _sha256(value: Any, field: str) -> str:
    if (not isinstance(value, str) or len(value) != 64
            or any(ch not in "0123456789abcdefABCDEF" for ch in value)):
        raise ValueError(f"{field} must be a SHA-256 hex digest")
    return value.lower()


def _atomic_create_json(path: Path, value: dict[str, Any]) -> str:
    """Create a JSON file with atomic visibility and no replacement semantics."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to replace existing receipt artifact: {path}")
    temporary = path.with_name(path.name + ".tmp")
    if temporary.exists() or temporary.is_symlink():
        raise FileExistsError(f"temporary receipt artifact already exists: {temporary}")
    payload = (json.dumps(value, sort_keys=True, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    fd = os.open(str(temporary), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    try:
        with os.fdopen(fd, "wb") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        # Same-directory rename is atomic. os.rename fails if the destination
        # appeared concurrently, preserving create-only run artifacts.
        os.rename(str(temporary), str(path))
    except BaseException:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass
        raise
    written = path.read_bytes()
    if written != payload:
        raise OSError(f"atomic receipt readback differs from bytes written: {path}")
    return hashlib.sha256(written).hexdigest()


def issue_admitted_launch_receipt(*, root: Path, spec: dict[str, Any],
                                  admission: dict[str, Any], lease_text: str,
                                  supervisor_sha256: str, spec_sha256: str,
                                  producer_module_sha256: str,
                                  receipt_issued_utc: str | None = None) -> dict[str, Any]:
    """Write the capture and admitted receipt from post-lease supervisor facts."""
    if spec.get("issue_id") != ISSUE_ID:
        raise ValueError("receipt producer is scoped to an explicit SCO-301 spec")
    holder = spec.get("holder")
    if not isinstance(holder, str) or not holder.startswith("SCO-301-"):
        raise ValueError("canonical lease holder must be the real SCO-301 run ID")
    gpu_index = spec.get("gpu_index")
    gpu_uuid = spec.get("gpu_uuid")
    if type(gpu_index) is not int or gpu_index < 0:
        raise ValueError("spec has no physical GPU index")
    if not isinstance(gpu_uuid, str) or not gpu_uuid.strip():
        raise ValueError("spec has no physical GPU UUID")
    gpu_uuid = gpu_uuid.strip()
    if gpu_index != 1:
        raise ValueError("this versioned source receipt grants only physical GPU1")
    if GPU_UUID_BY_INDEX.get(gpu_index) != gpu_uuid:
        raise ValueError("SCO-301 receipt is limited to the pinned WRX 4090 UUID/index pairs")
    supervisor_sha = _sha256(supervisor_sha256, "supervisor_sha256")
    spec_sha = _sha256(spec_sha256, "spec_sha256")
    producer_sha = _sha256(producer_module_sha256, "producer_module_sha256")
    if admission.get("policy_sha256") != POLICY_SHA256:
        raise ValueError("fresh admission did not bind the reconciled WRX policy")
    if admission.get("event_query_succeeded") is not True or admission.get("other_fatal_event_count") != 0:
        raise ValueError("fresh admission did not prove a successful zero-other-event query")
    if admission.get("event_record_exclusions") != EVENT_RECORD_EXCLUSIONS:
        raise ValueError("fresh admission event exclusions differ from the exact approved list")
    if admission.get("event_exclusion_authority") != EVENT_EXCLUSION_AUTHORITY:
        raise ValueError("fresh admission lacks the exact-record disposition authority")
    if sorted(spec.get("event_record_exclusions") or []) != EVENT_RECORD_EXCLUSIONS:
        raise ValueError("SCO-301 spec has broadened or incomplete event exclusions")
    if spec.get("event_record_exclusion_authority_comment") != EVENT_EXCLUSION_AUTHORITY:
        raise ValueError("SCO-301 spec has no matching event disposition authority")

    captured_utc = admission.get("captured_utc")
    captured_dt = _utc(captured_utc, "captured_utc")
    gpu_values = admission.get("gpu")
    if not isinstance(gpu_values, list) or not gpu_values or str(gpu_values[0]).strip() != gpu_uuid:
        raise ValueError("fresh admission GPU identity differs from the SCO-301 spec UUID")
    excluded_records = admission.get("excluded_event_records")
    if not isinstance(excluded_records, list):
        raise ValueError("fresh admission has no exact event-record observations")
    if any(int(row.get("recordId", -1)) not in EVENT_RECORD_EXCLUSIONS
           or row.get("provider") != "nvlddmkm"
           or int(row.get("eventId", -1)) != 153
           or int(row.get("level", -1)) != 2 for row in excluded_records):
        raise ValueError("fresh admission contains an event outside the exact approved records")

    lease_rows = [line for line in lease_text.splitlines()
                  if line.split("\t", 1)[0] == str(gpu_index)]
    if len(lease_rows) != 1:
        raise ValueError("canonical lease readback has a missing or duplicate GPU row")
    lease_row = lease_rows[0]
    fields = lease_row.split("\t")
    if len(fields) < 5 or fields[1] != holder:
        raise ValueError("canonical lease readback is not owned by this SCO-301 run")
    lease_acquired_utc = fields[3]
    lease_acquired_dt = _utc(lease_acquired_utc, "lease_acquired_utc")
    if lease_acquired_dt < captured_dt:
        raise ValueError("lease timestamp is not ordered after admission")

    capture_path = root / CAPTURE_NAME
    capture = {
        "label": "HOST / UNCLEAN",
        "evidence": "HOST",
        "capturedAtUtc": captured_utc,
        "scope": {"gpuIndex": gpu_index, "gpuUuid": gpu_uuid},
        "policySha256": POLICY_SHA256,
        "eventRecordExclusions": EVENT_RECORD_EXCLUSIONS,
        "eventExclusionAuthority": EVENT_EXCLUSION_AUTHORITY,
        "events": {
            "querySucceeded": True,
            "otherCount": 0,
            "excludedRecords": excluded_records,
        },
        "admission": {
            "gpu": gpu_values,
            "queues": admission.get("queues"),
            "canonicalLeaseBeforeAcquire": admission.get("canonical_lease_before_acquire"),
            "pausePresent": admission.get("pause_present"),
            "eFreeBytes": admission.get("e_free_bytes"),
        },
    }
    capture_sha = _atomic_create_json(capture_path, capture)
    issued_utc = receipt_issued_utc or datetime.now(timezone.utc).isoformat()
    issued_dt = _utc(issued_utc, "receipt_issued_utc")
    if issued_dt < lease_acquired_dt:
        raise ValueError("receipt timestamp is not ordered after lease acquisition")
    if (issued_dt - captured_dt).total_seconds() > 300:
        raise ValueError("fresh admission exceeded the 300-second receipt window")
    receipt = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "decision": "admitted",
        "issue_id": ISSUE_ID,
        "run_id": holder,
        "evidence": "HOST",
        "label": "UNCLEAN",
        "lease_acquired": True,
        "captured_utc": captured_utc,
        "lease_acquired_utc": lease_acquired_utc,
        "receipt_issued_utc": issued_utc,
        "gpu_index": gpu_index,
        "gpu_id": gpu_uuid,
        "lease_id": holder,
        "lease_row_sha256": hashlib.sha256(lease_row.encode("utf-8")).hexdigest(),
        "policy_sha256": POLICY_SHA256,
        "event_record_exclusions": EVENT_RECORD_EXCLUSIONS,
        "event_record_exclusion_authority": EVENT_EXCLUSION_AUTHORITY,
        "excluded_event_records": excluded_records,
        "other_fatal_event_count": 0,
        "admission_capture_path": str(capture_path),
        "admission_capture_sha256": capture_sha,
        "supervisor_sha256": supervisor_sha,
        "spec_sha256": spec_sha,
        "receipt_producer_module_sha256": producer_sha,
    }
    receipt_path = root / RECEIPT_NAME
    receipt_sha = _atomic_create_json(receipt_path, receipt)
    return {"path": receipt_path, "sha256": receipt_sha,
            "capture_path": capture_path, "capture_sha256": capture_sha,
            "receipt": receipt}


def child_launch_bindings(*, argv: list[str], receipt_path: Path, receipt_sha256: str,
                          supervisor_sha256: str, spec_sha256: str,
                          canonical_lease_path: str, supervisor_pid: int,
                          gpu_uuid: str) -> tuple[list[str], dict[str, str]]:
    """Bind a child trainer to this receipt and the direct supervisor process."""
    for field, value in (("receipt_sha256", receipt_sha256),
                         ("supervisor_sha256", supervisor_sha256),
                         ("spec_sha256", spec_sha256)):
        _sha256(value, field)
    if not canonical_lease_path or not gpu_uuid or supervisor_pid <= 0:
        raise ValueError("child launch binding is incomplete")
    if "--admitted-receipt" in argv or "--admitted-receipt-sha256" in argv:
        raise ValueError("launch spec must not override supervisor-owned receipt arguments")
    child_argv = [*argv, "--admitted-receipt", str(receipt_path),
                  "--admitted-receipt-sha256", receipt_sha256]
    child_env = {
        "CUDA_VISIBLE_DEVICES": gpu_uuid,
        "T64_WRX_ADMITTED_RECEIPT_PATH": str(receipt_path),
        "T64_WRX_ADMITTED_RECEIPT_SHA256": receipt_sha256,
        "T64_WRX_EXPECTED_SUPERVISOR_SHA256": supervisor_sha256,
        "T64_WRX_EXPECTED_SPEC_SHA256": spec_sha256,
        "T64_WRX_CANONICAL_LEASE_PATH": canonical_lease_path,
        "T64_WRX_SUPERVISOR_PID": str(supervisor_pid),
    }
    return child_argv, child_env

