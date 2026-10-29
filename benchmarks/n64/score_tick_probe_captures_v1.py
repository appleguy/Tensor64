#!/usr/bin/env python3
"""Score the frozen CPU and RSP Tick probes from private captures.

This is a score-only command. It refuses to overwrite its JSON result and
verifies both committed prediction freezes and their model source hashes before
opening any capture. Raw capture bytes are read-only and are never copied to
the result. The result contains integrity metadata and derived summaries only.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import statistics
import subprocess
import sys
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
PRIVATE_ROOT = Path("/Volumes/NVM/Tensor64-Private/working/physical-sc64/sco-209")

CPU_FREEZE_COMMIT = "457275c580f3591c356b9cd2a4b7887a08110148"
CPU_FREEZE_PATH = "benchmarks/n64/cpu_pipeline_ident_probe/preregistration_v1.json"
CPU_FREEZE_SHA256 = "38c234bd95be1ec45f81c7356ed9d7ae9240e8635127b258d9a2f4e37fae122f"
CPU_ROM_PATH = "benchmarks/n64/cpu_pipeline_ident_probe/cpu_pipeline_ident_probe.z64"
CPU_ROM_SHA256 = "5b68b12f51c3bfb1a66a5168c3c50a6dad697107af1c977eef4bcae7e396f006"
CPU_CAPTURE = PRIVATE_ROOT / "cpu-pipeline-ident-20261029"
CPU_TRANSCRIPT = PRIVATE_ROOT / "cpu-run.log"
CPU_BUILD_RECEIPT = ROOT / "benchmarks/n64/cpu_pipeline_ident_probe/build_receipt_v1.json"

RSP_FREEZE_COMMIT = "99b7462097eee380e742be5002b8f56500f69ab2"
RSP_FREEZE_PATH = "benchmarks/n64/rsp_pairing_ident_probe/predictions.frozen.json"
RSP_FREEZE_SHA256 = "c32c91d3eb3daefecfe078ac71993f78899e0b4075fbbc5c7c801b3a8bf4e877"
RSP_PREREG_PATH = "benchmarks/n64/rsp_pairing_ident_probe/preregistration.md"
RSP_ROM_PATH = "benchmarks/n64/rsp_pairing_ident_probe/t64_rsp_pairing_ident_probe.z64"
RSP_ROM_SHA256 = "ba904c0b29978fa87f0743c4ba38a0f62506b0423e8ada422235e4b386c6ad88"
RSP_CAPTURE = PRIVATE_ROOT / "rsp-pairing-ident-20261029"
RSP_TRANSCRIPT = PRIVATE_ROOT / "rsp-run.log"
RSP_BUILD_RECEIPT = ROOT / "benchmarks/n64/rsp_pairing_ident_probe/build_receipt.host.json"

CPU_VERIFIER = ROOT / "benchmarks/n64/cpu_pipeline_ident_probe/verify_capture.py"
RSP_VERIFIER = ROOT / "benchmarks/n64/rsp_pairing_ident_probe/verify_capture.py"
RUNNER_PATH = "scripts/run_rdram_probe_physical.py"
SESSION_PREFIX = b"T64RUNNER,SESSION,id="


class ScoreError(ValueError):
    pass


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def canonical(obj: object) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")


def git(args: list[str], *, binary: bool = False, check: bool = True):
    cp = subprocess.run(["git", *args], cwd=ROOT, stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE, check=False)
    if check and cp.returncode:
        detail = cp.stderr.decode("utf-8", errors="replace").strip()
        raise ScoreError(f"git {' '.join(args[:2])} failed: {detail}")
    if binary:
        return cp.stdout, cp.returncode
    return cp.stdout.decode("utf-8", errors="strict").strip(), cp.returncode


def committed_bytes(commit: str, rel: str) -> bytes:
    data, rc = git(["show", f"{commit}:{rel}"], binary=True, check=False)
    if rc:
        raise ScoreError(f"missing committed artifact {rel} at {commit}")
    return data


def require_ancestor(commit: str, label: str) -> None:
    _, rc = git(["merge-base", "--is-ancestor", commit, "HEAD"], check=False)
    if rc:
        raise ScoreError(f"{label} is not an ancestor of current HEAD")


def verify_frozen_file(commit: str, rel: str, expected_sha: str,
                       schema: str) -> dict:
    resolved, _ = git(["rev-parse", "--verify", f"{commit}^{{commit}}"])
    if resolved != commit:
        raise ScoreError(f"unexpected {schema} freeze commit identity")
    require_ancestor(commit, f"{schema} freeze commit")
    frozen = committed_bytes(commit, rel)
    if sha256(frozen) != expected_sha:
        raise ScoreError(f"committed {schema} freeze SHA-256 mismatch")
    worktree_path = ROOT / rel
    if not worktree_path.is_file() or worktree_path.read_bytes() != frozen:
        raise ScoreError(f"worktree {schema} freeze differs from its committed bytes")
    value = json.loads(frozen)
    if value.get("schema") != schema:
        raise ScoreError(f"unexpected {schema} freeze schema")
    return value


def verify_source_hashes(commit: str, hashes: dict, label: str) -> None:
    for rel, expected in hashes.items():
        if not re.fullmatch(r"[0-9a-f]{64}", str(expected)):
            raise ScoreError(f"invalid source hash in {label}: {rel}")
        if sha256(committed_bytes(commit, rel)) != expected:
            raise ScoreError(f"{label} source hash mismatch: {rel}")


def verify_freezes_before_captures() -> tuple[dict, dict, dict, dict]:
    """This function must complete before any private capture path is opened."""
    cpu = verify_frozen_file(CPU_FREEZE_COMMIT, CPU_FREEZE_PATH,
                             CPU_FREEZE_SHA256, "t64_cpu_pipeline_ident_prereg_v1")
    rsp = verify_frozen_file(RSP_FREEZE_COMMIT, RSP_FREEZE_PATH,
                             RSP_FREEZE_SHA256, "t64_rsp_pairing_predictions_v1")

    cpu_model_commit = cpu.get("source_commit")
    if not isinstance(cpu_model_commit, str) or len(cpu_model_commit) != 40:
        raise ScoreError("CPU freeze lacks its model source commit")
    require_ancestor(cpu_model_commit, "CPU model source commit")
    verify_source_hashes(cpu_model_commit, cpu.get("model_sha256", {}), "CPU model")

    rsp_model_commit = rsp.get("model_source_head_at_freeze")
    if not isinstance(rsp_model_commit, str) or len(rsp_model_commit) != 40:
        raise ScoreError("RSP freeze lacks its model source commit")
    require_ancestor(rsp_model_commit, "RSP model source commit")
    verify_source_hashes(rsp_model_commit, rsp.get("model_files_sha256", {}), "RSP model")

    cpu_receipt = json.loads(CPU_BUILD_RECEIPT.read_bytes())
    rsp_receipt = json.loads(RSP_BUILD_RECEIPT.read_bytes())
    if (cpu_receipt.get("schema") != "t64_cpu_pipeline_ident_build_v1" or
            cpu_receipt.get("prereg_commit") != CPU_FREEZE_COMMIT or
            cpu_receipt.get("prereg_sha256") != CPU_FREEZE_SHA256 or
            cpu_receipt.get("prereg_path") != CPU_FREEZE_PATH or
            cpu_receipt.get("rom_sha256") != CPU_ROM_SHA256):
        raise ScoreError("CPU build receipt does not bind the committed freeze and ROM")
    if (rsp_receipt.get("schema") != "t64_rsp_pairing_build_receipt_v1" or
            rsp_receipt.get("freeze_commit") != RSP_FREEZE_COMMIT or
            rsp_receipt.get("predictions_sha256") != RSP_FREEZE_SHA256 or
            rsp_receipt.get("rom_sha256") != RSP_ROM_SHA256):
        raise ScoreError("RSP build receipt does not bind the committed freeze and ROM")

    verify_source_hashes(cpu_receipt["source_commit"], cpu_receipt["source_sha256"], "CPU probe build")
    verify_source_hashes(rsp_receipt["source_commit"], rsp_receipt["source_files_sha256"], "RSP probe build")
    for rel, path, expected in ((CPU_ROM_PATH, ROOT / CPU_ROM_PATH, CPU_ROM_SHA256),
                                (RSP_ROM_PATH, ROOT / RSP_ROM_PATH, RSP_ROM_SHA256)):
        if not path.is_file() or sha256(path.read_bytes()) != expected:
            raise ScoreError(f"probe ROM artifact SHA-256 mismatch: {rel}")
    return cpu, rsp, cpu_receipt, rsp_receipt


def read_json(path: Path, label: str) -> dict:
    try:
        value = json.loads(path.read_bytes())
    except (OSError, json.JSONDecodeError) as exc:
        raise ScoreError(f"cannot read {label}: {exc}") from exc
    if not isinstance(value, dict):
        raise ScoreError(f"{label} must be a JSON object")
    return value


def checked_uuid(run: dict, raw: bytes, label: str) -> tuple[str, bytes]:
    session = run.get("runner_session_id")
    try:
        parsed = uuid.UUID(str(session))
    except (ValueError, AttributeError) as exc:
        raise ScoreError(f"{label} runner session UUID is invalid") from exc
    if parsed.version != 4 or str(parsed) != session:
        raise ScoreError(f"{label} runner session is not canonical UUIDv4")
    header, separator, payload = raw.partition(b"\n")
    expected = SESSION_PREFIX + session.encode("ascii")
    if not separator or header != expected or raw.count(SESSION_PREFIX) != 1:
        raise ScoreError(f"{label} raw capture UUID marker mismatch")
    if (run.get("runner_session_marker_flushed") is not True or
            run.get("capture_size_bytes") != len(raw) or run.get("capture_sha256") != sha256(raw) or
            run.get("capture_payload_size_bytes") != len(payload) or
            run.get("capture_payload_sha256") != sha256(payload)):
        raise ScoreError(f"{label} raw capture byte/hash binding mismatch")
    return session, payload


def verify_run_source_pins(run: dict, label: str) -> None:
    commit = run.get("repo_commit")
    if not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ScoreError(f"{label} run metadata lacks a full repository commit")
    require_ancestor(commit, f"{label} run repository commit")
    pins = run.get("helpers_sha256")
    if not isinstance(pins, dict) or not pins:
        raise ScoreError(f"{label} run metadata lacks helper source hashes")
    for rel, expected in pins.items():
        if rel == "sc64_deployer_executable":
            continue
        if not re.fullmatch(r"[0-9a-f]{64}", str(expected)):
            raise ScoreError(f"{label} helper hash is malformed: {rel}")
        if sha256(committed_bytes(commit, rel)) != expected:
            raise ScoreError(f"{label} helper source differs from run pin: {rel}")


def verify_readback(run: dict, capture_dir: Path, rom_path: Path,
                    expected_sha: str, label: str) -> dict:
    rom = rom_path.read_bytes()
    if sha256(rom) != expected_sha:
        raise ScoreError(f"{label} committed ROM SHA-256 mismatch")
    readback_path = capture_dir / "uploaded_rom_readback.z64"
    readback = readback_path.read_bytes()
    digest = sha256(readback)
    upload = run.get("upload_readback", {})
    if (readback != rom or digest != expected_sha or run.get("readback_sha256") != digest or
            run.get("rom_sha256") != expected_sha or run.get("byte_for_byte_match") is not True or
            run.get("readback_size_bytes") != len(rom) or
            upload.get("status") != "passed" or upload.get("sha256") != digest or
            upload.get("bytes") != len(rom)):
        raise ScoreError(f"{label} uploaded ROM readback does not match exact ROM bytes")
    return {"sha256": digest, "bytes": len(readback), "byte_for_byte_equal": True}


def marker_records(data: bytes, prefix: str) -> list[str]:
    text = data.decode("utf-8", errors="strict")
    records = []
    for line in text.splitlines():
        offset = line.find(prefix)
        if offset >= 0:
            records.append(line[offset:].strip())
    return records


def record_fields(line: str, marker: str) -> tuple[str, dict[str, str]]:
    if not line.startswith(marker + ","):
        raise ScoreError("malformed measurement record prefix")
    parts = line.split(",")
    kind, values = parts[1], {}
    for item in parts[2:]:
        if item.count("=") != 1:
            raise ScoreError("malformed measurement record field")
        key, value = item.split("=", 1)
        if not key or key in values:
            raise ScoreError("duplicate or empty measurement field")
        values[key] = value
    return kind, values


def int_field(row: dict[str, str], key: str, *, base: int = 10) -> int:
    value = row.get(key, "")
    pattern = r"[0-9]+" if base == 10 else r"[0-9a-f]+"
    if not re.fullmatch(pattern, value):
        raise ScoreError(f"invalid raw Count field {key}")
    result = int(value, base)
    if not 0 <= result <= 0xFFFFFFFF:
        raise ScoreError(f"raw Count field out of range: {key}")
    return result


def summary(values: list[int | float]) -> dict:
    ordered = sorted(values)
    if not ordered:
        raise ScoreError("cannot summarize an empty measurement set")
    quartiles = statistics.quantiles(ordered, n=4, method="inclusive") if len(ordered) > 1 else [ordered[0], ordered[0], ordered[0]]
    q1, q3 = quartiles[0], quartiles[2]
    return {"median": statistics.median(ordered), "min": ordered[0], "max": ordered[-1],
            "q1": q1, "q3": q3, "n": len(ordered)}


def import_verifier(path: Path, module_name: str, add_parent: bool = False):
    if add_parent:
        sys.path.insert(0, str(path.parent))
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ScoreError(f"cannot load strict verifier at {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score_cpu(cpu_freeze: dict, receipt: dict) -> dict:
    cap = CPU_CAPTURE
    run = read_json(cap / "run_meta.json", "CPU run metadata")
    if (run.get("schema") != "t64_cpu_pipeline_ident_run_v1" or run.get("status") != "complete" or
            run.get("strict_passed") is not True or run.get("physical_run_performed") is not True or
            run.get("passive_listener") is not True or run.get("prereg_commit") != CPU_FREEZE_COMMIT or
            run.get("prereg_sha256") != CPU_FREEZE_SHA256 or run.get("build_id") != receipt.get("build_id") or
            run.get("case_sha256") != receipt.get("case_sha256")):
        raise ScoreError("CPU run metadata does not bind a complete strict run to the frozen build")
    verify_run_source_pins(run, "CPU")
    raw_name = run.get("raw_capture_path")
    if not isinstance(raw_name, str) or Path(raw_name).name != raw_name:
        raise ScoreError("CPU raw capture filename is invalid")
    raw = (cap / raw_name).read_bytes()
    session, payload = checked_uuid(run, raw, "CPU")
    readback = verify_readback(run, cap, ROOT / CPU_ROM_PATH, CPU_ROM_SHA256, "CPU")
    spec = read_json(cap / "case_list.json", "CPU case list")
    strict = read_json(cap / "strict.json", "CPU strict result")
    transcript = CPU_TRANSCRIPT.read_bytes()

    verifier = import_verifier(CPU_VERIFIER, "tick_cpu_strict_verifier", add_parent=True)
    try:
        strict_result = verifier.verify(raw, spec, receipt, run)
        verifier.verify(payload, spec, receipt, None)
    except Exception as exc:
        raise ScoreError(f"CPU strict capture re-verification failed: {exc}") from exc
    if (strict.get("passed") is not True or strict.get("samples") != 1848 or strict.get("errors") != 0 or
            strict_result.get("samples") != 1848 or strict_result.get("errors") != 0 or
            len(spec.get("cases", [])) != 132 or spec.get("reps") != 7):
        raise ScoreError("CPU strict result, case list, or sample count is inconsistent")
    if marker_records(transcript, "T64CPU,") != marker_records(payload, "T64CPU,"):
        raise ScoreError("CPU supplied guest transcript differs from UUID-bound raw capture payload")

    rows = []
    for line in payload.decode("utf-8", errors="strict").splitlines():
        if not line.startswith("T64CPU,SAMPLE,"):
            continue
        kind, row = record_fields(line, "T64CPU")
        if kind != "SAMPLE":
            continue
        start, end = int_field(row, "start"), int_field(row, "end")
        independently_computed = (end - start) & 0xFFFFFFFF
        if independently_computed != int_field(row, "ticks"):
            raise ScoreError("CPU raw Count arithmetic differs from the logged delta")
        rows.append({"rep": int_field(row, "rep"), "case_id": int_field(row, "case"),
                     "role": row["role"], "ticks": independently_computed})
    cases = spec["cases"]
    if len(rows) != 1848:
        raise ScoreError(f"CPU raw sample count is {len(rows)}, expected 1848")
    by_id = {case["id"]: case for case in cases}
    paired: dict[tuple[int, int], dict[str, int]] = defaultdict(dict)
    target: dict[tuple[int, int], int] = {}
    null: dict[tuple[int, int], int] = {}
    for row in rows:
        key = (row["rep"], row["case_id"])
        paired[key][row["role"]] = row["ticks"]
        (target if row["role"] == "case" else null)[key] = row["ticks"]
    deltas: dict[str, list[int]] = defaultdict(list)
    detail: dict[str, dict] = {}
    for rep in range(7):
        for case_id, case in by_id.items():
            key = (rep, case_id)
            if set(paired[key]) != {"case", "null"}:
                raise ScoreError("CPU case/repetition does not have one target and one null sample")
            name = case["name"]
            deltas[name].append(target[key] - null[key])
    frozen_cases = {row["case"]: row for row in cpu_freeze["cases"]}
    summaries = []
    for case in cases:
        name = case["name"]
        frozen = frozen_cases.get(name)
        if frozen is None:
            raise ScoreError(f"CPU freeze is missing capture case {name}")
        reps = deltas[name]
        numeric = frozen.get("prediction_delta_count_ticks")
        unsupported = frozen.get("unsupported", [])
        if numeric is None:
            claim = "no claim: symbolic uncached instruction-fetch contribution"
        elif unsupported:
            claim = "no claim for unsupported mechanism"
        else:
            claim = "numeric projection; frozen preregistration defines no pass band"
        observed = summary(reps)
        predicted = numeric if claim.startswith("numeric") else None
        summaries.append({
            "case": name,
            "claim_status": claim,
            "no_claim_reasons": unsupported if predicted is None else [],
            "prediction_count_ticks": predicted,
            "measured_target_minus_null_count_ticks": observed,
            "signed_error_measured_minus_predicted_count_ticks":
                (observed["median"] - predicted) if predicted is not None else None,
            "pass_fail": "not prespecified: no frozen CPU pass band" if predicted is not None else "no claim",
            "cached_trace_prediction_count_ticks": frozen.get("cached_trace_prediction_delta_count_ticks"),
        })

    def cpu_family(name: str) -> str:
        return re.sub(r"_n\d+_(?:cached|uncached)$", "", name)

    for row in summaries:
        row["family"] = cpu_family(row["case"])
    for family in sorted({row["family"] for row in summaries}):
        subset = [row for row in summaries if row["family"] == family]
        claimed = [row for row in subset if row["prediction_count_ticks"] is not None]
        no_claim = [row for row in subset if row["prediction_count_ticks"] is None]
        family_scores = {"family": family, "numeric_case_count": len(claimed),
                         "no_claim_case_count": len(no_claim),
                         "case_scores": subset,
                         "verdict": "no claim" if not claimed else "numeric projections scored; no frozen pass band"}
        detail[family] = family_scores

    # These are explicitly unsupported domains, regardless of numeric cached-trace
    # projections carried in the preregistration for bookkeeping.
    no_claim_gaps = {
        "branch_recovery": [r for r in summaries if r["case"].startswith("branch_")],
        "store_buffer": [r for r in summaries if r["case"].startswith("storeload_")],
        "uncached_instruction_fetch": [r for r in summaries if r["case"].endswith("_uncached")],
        "cp0_read_interlocks": [],
    }
    return {
        "evidence_class": "PHYS diagnostic / UNCLEAN; no independent review",
        "verification": {"strict_status": "passed", "samples": 1848, "errors": 0,
                         "cases": 132, "repetitions": 7, "uuid_marker_valid": True,
                         "session_id": session, "raw_capture_sha256": sha256(raw),
                         "guest_payload_sha256": sha256(payload), "transcript_matches_payload_records": True,
                         "rom_readback": readback},
        "metric": "within-repetition target-minus-null modular CP0 Count ticks; seven-repeat median; lengths kept separate",
        "case_scores": summaries,
        "family_scores": detail,
        "no_claim_gaps": {
            name: {"case_count": len(rows_for_gap),
                  "measured_context": [{k: row[k] for k in ("case", "measured_target_minus_null_count_ticks")}
                                       for row in rows_for_gap],
                  "status": "no claim; measured values are context only"}
            for name, rows_for_gap in no_claim_gaps.items()
        },
        "limitations": ["CPU freeze specified no calibrated pass band; numeric error is descriptive, not a pass/fail.",
                        "Uncached code fetch, branch recovery, store-buffer behavior, and CP0-read interlocks remain gaps.",
                        "Count is kept in raw ticks; no external clock calibration or population generalization is claimed."],
    }


def score_rsp(rsp_freeze: dict, receipt: dict) -> dict:
    cap = RSP_CAPTURE
    run = read_json(cap / "run_meta.json", "RSP run metadata")
    if (run.get("schema") != "t64_rsp_pairing_ident_run_v1" or run.get("status") != "complete" or
            run.get("strict_passed") is not True or run.get("physical_run_performed") is not True or
            run.get("passive_listener") is not True or run.get("freeze_commit") != RSP_FREEZE_COMMIT or
            run.get("predictions_sha256") != RSP_FREEZE_SHA256 or
            run.get("preregistration_sha256") != receipt.get("preregistration_sha256") or
            run.get("build_id") != receipt.get("build_id")):
        raise ScoreError("RSP run metadata does not bind a complete strict run to the frozen build")
    verify_run_source_pins(run, "RSP")
    raw_name = run.get("raw_capture_path")
    if not isinstance(raw_name, str) or Path(raw_name).name != raw_name:
        raise ScoreError("RSP raw capture filename is invalid")
    raw = (cap / raw_name).read_bytes()
    session, payload = checked_uuid(run, raw, "RSP")
    readback = verify_readback(run, cap, ROOT / RSP_ROM_PATH, RSP_ROM_SHA256, "RSP")
    guest_path = cap / str(run.get("guest_payload_path", ""))
    if guest_path.name != "usb_guest_raw.txt" or guest_path.read_bytes() != payload:
        raise ScoreError("RSP guest payload differs from UUID-bound raw capture")
    transcript = RSP_TRANSCRIPT.read_bytes()
    if marker_records(transcript, "T64RSPPAIR,") != marker_records(payload, "T64RSPPAIR,"):
        raise ScoreError("RSP supplied guest transcript differs from UUID-bound raw capture payload")

    manifest_path = Path(str(receipt.get("case_list_path", ""))).expanduser().resolve()
    expected_build_dir = (ROOT / "benchmarks/n64/rsp_pairing_ident_probe/build").resolve()
    if manifest_path.parent != expected_build_dir or not manifest_path.is_file():
        raise ScoreError("RSP case list is missing or outside the registered build directory")
    manifest_bytes = manifest_path.read_bytes()
    manifest = read_json(manifest_path, "RSP case list")
    if (sha256(canonical(manifest)) != receipt.get("case_list_sha256") or
            sha256(manifest_bytes) != receipt.get("case_list_file_sha256")):
        raise ScoreError("RSP private case list differs from the frozen build receipt")
    strict = read_json(cap / "strict.json", "RSP strict result")
    verifier = import_verifier(RSP_VERIFIER, "tick_rsp_strict_verifier")
    try:
        strict_result = verifier.verify(payload.decode("utf-8", errors="strict"), manifest, receipt)
    except Exception as exc:
        raise ScoreError(f"RSP strict capture re-verification failed: {exc}") from exc
    if (strict.get("passed") is not True or strict.get("uuid_marker_matches") is not True or
            strict.get("rom_readback_passed") is not True or strict_result.get("sample_rows") != 2156 or
            strict_result.get("cases") != 154 or strict_result.get("repetitions") != 7 or
            len(manifest.get("cases", [])) != 154 or manifest.get("reps") != 7):
        raise ScoreError("RSP strict result, case list, or sample count is inconsistent")

    cases = manifest["cases"]
    by_id = {case["id"]: case for case in cases}
    rows = []
    for line in payload.decode("utf-8", errors="strict").splitlines():
        if not line.startswith("T64RSPPAIR,SAMPLE,"):
            continue
        kind, row = record_fields(line, "T64RSPPAIR")
        if kind != "SAMPLE":
            continue
        start, end = int_field(row, "start"), int_field(row, "end")
        independently_computed = (end - start) & 0xFFFFFFFF
        if independently_computed != int_field(row, "ticks"):
            raise ScoreError("RSP raw Count arithmetic differs from the logged delta")
        rows.append({"rep": int_field(row, "rep"), "case_id": int_field(row, "case"),
                     "case": row["name"], "role": row["role"], "ticks": independently_computed})
    if len(rows) != 2156:
        raise ScoreError(f"RSP raw sample count is {len(rows)}, expected 2156")
    paired: dict[tuple[int, int], dict[str, int]] = defaultdict(dict)
    role_ticks: dict[str, dict[str, list[int]]] = defaultdict(lambda: {"case": [], "null": []})
    for row in rows:
        key = (row["rep"], row["case_id"])
        if by_id[row["case_id"]]["name"] != row["case"]:
            raise ScoreError("RSP sample name does not match case-list identity")
        paired[key][row["role"]] = row["ticks"]
        role_ticks[row["case"]][row["role"]].append(row["ticks"])
    deltas: dict[str, list[int]] = defaultdict(list)
    for rep in range(7):
        for case_id, case in by_id.items():
            roles = paired[(rep, case_id)]
            if set(roles) != {"case", "null"}:
                raise ScoreError("RSP case/repetition does not have one target and one null sample")
            deltas[case["name"]].append(roles["case"] - roles["null"])

    projections = {row["name"]: row for row in rsp_freeze["projections"]}
    profile_names = ("ares_registers_v1", "conservative_v1")
    case_scores = []
    score_by_profile_case = {profile: {} for profile in profile_names}
    for case in cases:
        name = case["name"]
        projection = projections.get(name)
        if projection is None:
            raise ScoreError(f"RSP freeze is missing capture case {name}")
        measured = summary(deltas[name])
        target_summary = summary(role_ticks[name]["case"])
        null_summary = summary(role_ticks[name]["null"])
        profile_results = {}
        for profile in profile_names:
            item = projection.get("profiles", {}).get(profile, {})
            nominal = item.get("nominal_count_delta")
            if not isinstance(nominal, dict):
                result = {"claim_status": "no claim", "prediction_count_ticks": None,
                          "measured_target_minus_null_count_ticks": measured,
                          "pass_fail": "no claim"}
                profile_results[profile] = result
                score_by_profile_case[profile][name] = None
                continue
            predicted = nominal["numerator"] / nominal["denominator"]
            residuals = [value - predicted for value in deltas[name]]
            residual_summary = summary(residuals)
            same_positive_sign = all(value > 0 for value in residuals)
            same_negative_sign = all(value < 0 for value in residuals)
            threshold = max(16.0, 0.10 * abs(predicted))
            contradicted = ((same_positive_sign or same_negative_sign) and
                            abs(residual_summary["median"]) > threshold)
            result = {
                "claim_status": "numeric projection",
                "prediction_count_ticks": predicted,
                "prediction_rational": f"{nominal['numerator']}/{nominal['denominator']}",
                "measured_target_minus_null_count_ticks": measured,
                "measured_target_count_ticks": target_summary,
                "measured_null_count_ticks": null_summary,
                "signed_error_measured_minus_predicted_count_ticks": measured["median"] - predicted,
                "per_repeat_residuals_count_ticks": residuals,
                "median_residual_count_ticks": residual_summary["median"],
                "screen_threshold_count_ticks": threshold,
                "all_seven_residuals_same_strict_sign": same_positive_sign or same_negative_sign,
                "frozen_rejection_screen": "contradicted" if contradicted else "not contradicted",
                "pass_fail": "FAIL" if contradicted else "PASS (not contradicted by frozen screen)",
                "projection_limit": projection.get("projection_limit"),
                "rules": projection.get("rules", []),
            }
            profile_results[profile] = result
            score_by_profile_case[profile][name] = {"predicted": predicted, "deltas": deltas[name],
                                                    "family": case["family"], "rules": projection.get("rules", [])}
        case_scores.append({"case": name, "family": case["family"], "rules": projection.get("rules", []),
                            "measured_target_minus_null_count_ticks": measured,
                            "profiles": profile_results})

    family_scores = {}
    for profile in profile_names:
        family_scores[profile] = {}
        for family in sorted({case["family"] for case in cases}):
            subset = [row for row in case_scores if row["family"] == family]
            numeric = [row for row in subset if row["profiles"][profile]["prediction_count_ticks"] is not None]
            rejected = [row["case"] for row in numeric
                        if row["profiles"][profile]["frozen_rejection_screen"] == "contradicted"]
            errors = [row["profiles"][profile]["signed_error_measured_minus_predicted_count_ticks"]
                      for row in numeric]
            observed_medians = [row["measured_target_minus_null_count_ticks"]["median"] for row in numeric]
            predicted_values = [row["profiles"][profile]["prediction_count_ticks"] for row in numeric]
            family_scores[profile][family] = {
                "numeric_cases": len(numeric), "no_claim_cases": len(subset) - len(numeric),
                "contradicted_cases": rejected,
                "median_prediction_across_cases_count_ticks": statistics.median(predicted_values) if numeric else None,
                "prediction_range_across_cases_count_ticks": [min(predicted_values), max(predicted_values)] if numeric else None,
                "median_measured_case_median_count_ticks": statistics.median(observed_medians) if numeric else None,
                "measured_case_median_range_count_ticks": [min(observed_medians), max(observed_medians)] if numeric else None,
                "median_signed_error_across_cases_count_ticks": statistics.median(errors) if numeric else None,
                "signed_error_range_across_cases_count_ticks": [min(errors), max(errors)] if numeric else None,
                "verdict": "no claim" if not numeric else ("FAIL" if rejected else "PASS (not contradicted by frozen screen)"),
            }

    contrasts = score_contrasts(cases, score_by_profile_case)
    return {
        "evidence_class": "PHYS diagnostic / UNCLEAN; no independent review",
        "verification": {"strict_status": "passed", "samples": 2156, "errors": 0,
                         "cases": 154, "repetitions": 7, "uuid_marker_valid": True,
                         "session_id": session, "raw_capture_sha256": sha256(raw),
                         "guest_payload_sha256": sha256(payload), "transcript_matches_payload_records": True,
                         "rom_readback": readback},
        "metric": "within-repetition target-minus-null modular CPU CP0 Count ticks for SP start-to-HALT observation; nominal 3/4 conversion is uncalibrated",
        "case_scores": case_scores,
        "family_scores": family_scores,
        "contrast_scores": contrasts,
        "no_claim_cases": [{"case": row["case"], "family": row["family"], "rules": row["rules"],
                            "measured_target_minus_null_count_ticks": row["measured_target_minus_null_count_ticks"]}
                           for row in case_scores
                           if any(profile_results["claim_status"] == "no claim"
                                  for profile_results in row["profiles"].values())],
        "limitations": ["The two profiles are Tick projections; this is not an Ares emulator run.",
                        "The frozen screen is a planning rejection screen, not a confidence interval or proof of pairing.",
                        "Raw fake fields, partial-lane masks, divider timing and transpose remain incomplete or unmodelled.",
                        "The sample suite is non-exhaustive; no DMA/RDRAM/PI contention, external calibration, or cross-console generalization is claimed."],
    }


def score_contrasts(cases: list[dict], score_by_profile_case: dict) -> dict:
    """Apply the preregistered residual screen to controlled case-name contrasts."""
    names = {case["name"] for case in cases}
    definitions: list[tuple[str, str, str, str, str]] = []

    def pair(family: str, rule: str, label: str, a: str, b: str) -> None:
        if a in names and b in names:
            definitions.append((family, rule, label, a, b))

    # Pair-class direction and instruction-class controls (R02/R03/R09).
    for operation in ("alu", "scalar_load", "scalar_store", "vector_load", "vector_store", "mfc2", "mtc2", "cfc2", "ctc2"):
        pair("pair_class", "R02", f"order_{operation}", f"pair_{operation}_su_vu", f"pair_{operation}_vu_su")
    # Directional vector hazards, control-register order, and group-wait controls.
    for producer in ("lqv", "mtc2"):
        for relation in ("raw", "waw"):
            pair("vector_pair_conflict", "R03", f"{producer}_{relation}_order",
                 f"vector_{producer}_{relation}_forward", f"vector_{producer}_{relation}_reverse")
    pair("vector_pair_conflict", "R03", "vector_to_mfc2_order", "vector_to_mfc2_0", "vector_to_mfc2_1")
    for move in ("ctc2", "cfc2"):
        for control in range(3):
            pair("control_pair_conflict", "R04", f"{move}_control{control}_order",
                 f"control_{move}_{control}_0", f"control_{move}_{control}_1")
    pair("group_wait", "R10", "dependent_vs_independent_second",
         "group_wait_dependent_second", "group_wait_independent_second")

    # Repetition-gap contrasts for readiness, load/store distance, flags and ACC.
    for prefix, family, rule in (("vector_raw", "distance", "R07"),
                                 ("vector_load_use", "distance", "R07"),
                                 ("mtc2_use", "distance", "R07"),
                                 ("scalar_load_use", "distance", "R08"),
                                 ("scalar_alu_use", "distance", "R08"),
                                 ("store_after_scalar_load", "load_store", "R09"),
                                 ("store_after_vector_load", "load_store", "R09"),
                                 ("acc_chain", "accumulator", "R12"),
                                 ("flags_carry", "flags", "R11"),
                                 ("flags_compare_merge", "flags", "R11")):
        for gap in range(4):
            pair(family, rule, f"{prefix}_g{gap}_vs_g{gap+1}", f"{prefix}_g{gap}", f"{prefix}_g{gap+1}")
    for a in (1, 2, 4):
        b = a * 2
        pair("register_reuse", "R07", f"ring{a}_vs_ring{b}", f"register_reuse_ring{a}", f"register_reuse_ring{b}")

    # Branch factors, raw-field controls, and the preregistered LDV address check.
    for taken in range(2):
        for filled in range(2):
            pair("branch", "R05/R06", f"target_alignment_t{taken}_f{filled}",
                 f"branch_t{taken}_fill{filled}_target0", f"branch_t{taken}_fill{filled}_target4")
    for filled in range(2):
        for target in (0, 4):
            pair("branch", "R05/R06", f"taken_vs_untaken_f{filled}_target{target}",
                 f"branch_t0_fill{filled}_target{target}", f"branch_t1_fill{filled}_target{target}")
    for taken in range(2):
        for target in (0, 4):
            pair("branch", "R05/R06", f"filled_vs_empty_t{taken}_target{target}",
                 f"branch_t{taken}_fill0_target{target}", f"branch_t{taken}_fill1_target{target}")
    for producer in ("lqv", "mtc2"):
        for opcode in ("vmov", "vnop"):
            raw_field = "de" if opcode == "vmov" else "vd"
            base = f"fake_{opcode}_{producer}_{raw_field}4"
            for value in (12, 20, 28):
                pair("raw_fake", "R13/R15", f"{opcode}_{producer}_{raw_field}4_vs_{value}",
                     base, f"fake_{opcode}_{producer}_{raw_field}{value}")
    pair("raw_fake", "R15", "ltv_vnop_vs_disjoint", "fake_vnop_ltv", "fake_vnop_ltv_disjoint")
    for address in ("408", "410", "418", "480", "488"):
        pair("dmem_address", "R16/R17", f"ldv_400_vs_{address}",
             "dmem_ldv_400", f"dmem_ldv_{address}")

    result = {profile: [] for profile in score_by_profile_case}
    for family, rule, label, a, b in definitions:
        for profile, cases_by_name in score_by_profile_case.items():
            left, right = cases_by_name.get(a), cases_by_name.get(b)
            if left is None or right is None:
                result[profile].append({"family": family, "rule": rule, "contrast": label,
                                        "cases": [a, b], "claim_status": "no claim in one or both projections"})
                continue
            predicted = left["predicted"] - right["predicted"]
            observed = [x - y for x, y in zip(left["deltas"], right["deltas"])]
            residuals = [value - predicted for value in observed]
            med = statistics.median(residuals)
            threshold = max(16.0, 0.10 * abs(predicted))
            one_sign = all(value > 0 for value in residuals) or all(value < 0 for value in residuals)
            contradicted = one_sign and abs(med) > threshold
            result[profile].append({
                "family": family, "rule": rule, "contrast": label, "cases": [a, b],
                "prediction_contrast_count_ticks": predicted,
                "measured_contrast_count_ticks": summary(observed),
                "per_repeat_residuals_count_ticks": residuals,
                "median_residual_count_ticks": med,
                "screen_threshold_count_ticks": threshold,
                "all_seven_residuals_same_strict_sign": one_sign,
                "frozen_rejection_screen": "contradicted" if contradicted else "not contradicted",
            })
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        default=ROOT / "benchmarks/n64/tick_probe_score_20261029.json")
    args = parser.parse_args()
    output = args.output.expanduser()
    if output.exists():
        raise SystemExit(f"refusing to overwrite score result: {output}")

    # Hard stop: no private capture is opened until this complete lineage check passes.
    cpu_freeze, rsp_freeze, cpu_receipt, rsp_receipt = verify_freezes_before_captures()
    cpu = score_cpu(cpu_freeze, cpu_receipt)
    rsp = score_rsp(rsp_freeze, rsp_receipt)

    result = {
        "schema": "t64_tick_cpu_rsp_frozen_score_v1",
        "evidence_class": "PHYS diagnostic / UNCLEAN; no independent review",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
        "freeze_guard": {
            "checked_before_capture_reads": True,
            "cpu_freeze_commit": CPU_FREEZE_COMMIT,
            "cpu_freeze_path": CPU_FREEZE_PATH,
            "cpu_freeze_sha256": CPU_FREEZE_SHA256,
            "cpu_model_source_commit": cpu_freeze["source_commit"],
            "cpu_model_source_sha256": cpu_freeze["model_sha256"],
            "rsp_freeze_commit": RSP_FREEZE_COMMIT,
            "rsp_freeze_path": RSP_FREEZE_PATH,
            "rsp_freeze_sha256": RSP_FREEZE_SHA256,
            "rsp_model_source_commit": rsp_freeze["model_source_head_at_freeze"],
            "rsp_model_source_sha256": rsp_freeze["model_files_sha256"],
        },
        "cpu_pipeline_probe": cpu,
        "rsp_pairing_probe": rsp,
        "cross_probe_comparability": "Do not compare absolute Count values across the CPU and RSP probes. Their kernels, observers, intervals and frozen metrics differ; compare only within-probe target-minus-null contrasts.",
        "residuals": ["One console/cart and one capture per probe; not population calibration.",
                      "UNCLEAN diagnostic evidence; no independent review, clean-data claim, training, quality, speed or fit claim.",
                      "Probe coverage is non-exhaustive; unsupported mechanisms remain explicit no-claim items."],
    }
    payload = json.dumps(result, sort_keys=True, indent=2) + "\n"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", encoding="utf-8") as stream:
        stream.write(payload)
    print(json.dumps({"output": str(output), "schema": result["schema"],
                      "cpu_samples": cpu["verification"]["samples"],
                      "rsp_samples": rsp["verification"]["samples"],
                      "freeze_guard_before_capture_reads": True}, sort_keys=True))


if __name__ == "__main__":
    try:
        main()
    except ScoreError as exc:
        raise SystemExit(f"score rejected: {exc}") from exc
