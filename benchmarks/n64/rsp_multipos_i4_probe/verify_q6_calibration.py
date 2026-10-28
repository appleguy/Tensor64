#!/usr/bin/env python3
"""Verify the preregistered SP-DMA anchor repeat offline; never accesses hardware."""
from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timedelta
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys

from runner_capture_binding import validate_runner_capture_binding


ROOT = Path(__file__).resolve().parents[3]
PREDICTION_REL = Path("codesign/event_sim/q6_calibration_prediction_v1.json")
PLAN_REL = Path("codesign/event_sim/q6_calibration_plan_v1.json")
CANDIDATE_PREDICTION_REL = Path("codesign/event_sim/q6_multiposition_prediction_v1.json")
CANDIDATE_EVENT_PLAN_REL = Path("codesign/event_sim/q6_multiposition_event_plan_v1.json")
BUILD_MANIFEST_REL = Path("benchmarks/n64/rsp_multipos_i4_probe/q6_build_manifest.json")
PURPOSE = "Q6 calibration-only repeat of the same-ROM pf-minus-pf8 SP-DMA anchor"
ROM_SHA256_RE = re.compile(r"[0-9a-f]{64}")
FIXTURES = 4
ARMS = tuple(range(1, 9))
LENGTHS = (64, 256, 1024)
T95_DF3 = 3.182


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(repo: Path, *args: str) -> bytes:
    try:
        result = subprocess.run(["git", "-C", str(repo), *args], check=True,
                                capture_output=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"cannot read committed calibration evidence: {args[0]}") from exc
    return result.stdout


def _committed_blob(repo: Path, commit: str, path: str) -> bytes:
    return _git(repo, "show", f"{commit}:{path}")


def _utc(value: object, label: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"runner run.json has an empty {label}")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"runner run.json has invalid {label}") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ValueError(f"runner run.json {label} must be UTC")
    return parsed


def _load_run(path: Path, rom: Path) -> dict:
    try:
        run = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read runner run.json: {exc}") from exc
    if not isinstance(run, dict):
        raise ValueError("runner run.json must be a JSON object")
    required = (
        "purpose", "rom", "rom_sha256", "rom_size", "repo_pin", "port_uri",
        "session_port", "started_utc", "finished_utc", "status", "upload",
        "upload_flags", "pre_upload_readback", "post_upload_readback",
        "byte_for_byte_match", "teardown_reboot", "host_debug_listener",
        "runner_session_id", "capture_sha256", "capture_size_bytes",
    )
    missing = [key for key in required if key not in run]
    if missing:
        raise ValueError(f"runner run.json is missing required fields: {missing}")
    if run.get("purpose") != PURPOSE:
        raise ValueError("runner run.json purpose is not the preregistered Q6 calibration arm")
    if run.get("status") != "complete":
        raise ValueError("calibration capture requires runner status complete")
    if (not isinstance(run.get("rom"), str) or not Path(run["rom"]).is_absolute() or
            Path(run["rom"]).resolve() != rom.resolve()):
        raise ValueError("runner run.json ROM path does not match --rom")
    rom_sha = _sha(rom.read_bytes())
    if (run.get("rom_sha256") != rom_sha or type(run.get("rom_size")) is not int or
            run["rom_size"] != rom.stat().st_size):
        raise ValueError("runner run.json ROM hash/size does not match --rom")

    pin = run.get("repo_pin")
    if (not isinstance(pin, dict) or pin.get("schema") != "tensor64-sc64-pin-v1" or
            not isinstance(pin.get("commit"), str) or
            not re.fullmatch(r"[0-9a-f]{40}", pin["commit"]) or
            not isinstance(pin.get("guard"), str) or not pin["guard"].strip() or
            pin.get("all_modules_match") is not True):
        raise ValueError("runner run.json has no valid clean repository pin")
    for key in ("port_uri", "session_port"):
        if not isinstance(run.get(key), str) or not run[key].strip():
            raise ValueError(f"runner run.json has an empty {key}")
    started = _utc(run.get("started_utc"), "started_utc")
    finished = _utc(run.get("finished_utc"), "finished_utc")
    if started > finished:
        raise ValueError("runner run.json finished_utc precedes started_utc")

    upload = run.get("upload")
    readback = run.get("post_upload_readback")
    listener = run.get("host_debug_listener")
    if (not isinstance(upload, dict) or upload.get("returncode") != 0 or
            not isinstance(readback, dict) or readback.get("returncode") != 0 or
            readback.get("byte_for_byte_match") is not True or
            readback.get("sha256") != rom_sha or run.get("byte_for_byte_match") is not True or
            not isinstance(run.get("upload_flags"), list) or
            run.get("teardown_reboot") is not True or
            not isinstance(listener, dict) or listener.get("passive") is not True):
        raise ValueError("runner run.json does not confirm upload, readback, passive capture, and teardown")
    return run


def _json_object(raw: bytes, label: str) -> dict:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"committed {label} is invalid JSON") from exc
    if not isinstance(value, dict):
        raise ValueError(f"committed {label} must be a JSON object")
    return value


def _committed_inputs(repo: Path, commit: str, rom: Path,
                      run_started: datetime) -> tuple[dict, str, str, str]:
    prediction_raw = _committed_blob(repo, commit, PREDICTION_REL.as_posix())
    prediction_sha = _sha(prediction_raw)
    prediction = _json_object(prediction_raw, "Q6 calibration prediction")
    if (prediction.get("schema") != "tensor64.q6-calibration-prediction.v1" or
            prediction.get("prediction_kind") != "calibration-only" or
            prediction.get("status") != "REGISTERED" or
            prediction.get("registration_eligible") is not True or
            prediction.get("calibration_id") != "rsp-dma-hide-1k-exposure-repeat-v1" or
            prediction.get("purpose") != PURPOSE):
        raise ValueError("committed Q6 calibration prediction is not a registered calibration-only prediction")

    plan_raw = _committed_blob(repo, commit, PLAN_REL.as_posix())
    plan = _json_object(plan_raw, "Q6 calibration plan")
    first_arm = plan.get("first_arm")
    if (plan.get("schema") != "tensor64.q6-calibration-plan.v1" or
            plan.get("status") != "CALIBRATION_ONLY_PREDECLARED" or
            plan.get("candidate_prediction_status") != "NOT_REGISTERABLE" or
            not isinstance(first_arm, dict) or
            first_arm.get("id") != prediction.get("calibration_id") or
            first_arm.get("prediction") != PREDICTION_REL.as_posix() or
            first_arm.get("prediction_sha256") != prediction_sha or
            first_arm.get("verifier") != "benchmarks/n64/rsp_multipos_i4_probe/verify_q6_calibration.py" or
            first_arm.get("run_purpose") != PURPOSE):
        raise ValueError("committed plan does not predeclare this calibration-only run")

    candidate_raw = _committed_blob(repo, commit, CANDIDATE_PREDICTION_REL.as_posix())
    candidate = _json_object(candidate_raw, "production-Q6 candidate prediction")
    event_raw = _committed_blob(repo, commit, CANDIDATE_EVENT_PLAN_REL.as_posix())
    event_plan = _json_object(event_raw, "production-Q6 event plan")
    manifest_raw = _committed_blob(repo, commit, BUILD_MANIFEST_REL.as_posix())
    manifest = _json_object(manifest_raw, "production-Q6 build manifest")
    manifest_rom = manifest.get("rom")
    addresses = manifest.get("runtime_buffers_physical24")
    address_binding = candidate.get("address_binding")
    event_address_binding = event_plan.get("address_binding")
    if (manifest.get("schema") != "tensor64.q6-build-manifest.v1" or
            not isinstance(addresses, dict) or
            set(addresses) != {"codes", "scales", "acts", "metadata", "outputs"} or
            any(type(addresses[key]) is not int or not 0 <= addresses[key] < (1 << 24) or
                addresses[key] & 0x0F for key in addresses)):
        raise ValueError("committed Q6 build manifest has no valid PhysicalAddr24 tuple")
    if (candidate.get("schema") != "tensor64.q6-tick-prediction.v1" or
            candidate.get("status") != "NOT_REGISTERABLE" or
            candidate.get("registration_eligible") is not False or
            candidate.get("build_manifest_path") != BUILD_MANIFEST_REL.as_posix() or
            candidate.get("build_manifest_sha256") != _sha(manifest_raw) or
            not isinstance(manifest_rom, dict) or
            candidate.get("rom_sha256") != manifest_rom.get("sha256") or
            not isinstance(address_binding, dict) or
            address_binding.get("schema") != "tensor64.q6-address-binding.v1" or
            address_binding.get("status") != "BUILD_EXACT_UNCALIBRATED" or
            address_binding.get("method") != "exact_build_manifest_physical24" or
            address_binding.get("build_manifest_path") != BUILD_MANIFEST_REL.as_posix() or
            address_binding.get("buffers_physical24") != addresses or
            address_binding.get("service_cost_status") != "UNPRICED" or
            candidate.get("event_plan_path") != CANDIDATE_EVENT_PLAN_REL.as_posix() or
            candidate.get("event_plan_sha256") != _sha(event_raw) or
            not isinstance(event_address_binding, dict) or
            event_address_binding.get("method") != "exact_build_manifest_physical24" or
            event_plan.get("schema") != "tensor64.q6-tick-event-plan.v1" or
            event_plan.get("status") != "NOT_REGISTERABLE" or
            event_plan.get("registration_eligible") is not False):
        raise ValueError("production-Q6 candidate must remain bound and NOT_REGISTERABLE")
    candidate_ref = prediction.get("candidate_prediction")
    if (candidate_ref != {"path": CANDIDATE_PREDICTION_REL.as_posix(),
                          "required_status": "NOT_REGISTERABLE"}):
        raise ValueError("calibration prediction does not keep the Q6 candidate non-registerable")

    rom_identity = prediction.get("rom")
    expected_rom_sha = rom_identity.get("sha256") if isinstance(rom_identity, dict) else None
    expected_rom_size = rom_identity.get("size_bytes") if isinstance(rom_identity, dict) else None
    if (not isinstance(expected_rom_sha, str) or not ROM_SHA256_RE.fullmatch(expected_rom_sha) or
            type(expected_rom_size) is not int or expected_rom_size <= 0 or
            expected_rom_sha != _sha(rom.read_bytes()) or expected_rom_size != rom.stat().st_size):
        raise ValueError("calibration ROM does not match the committed calibration prediction")
    if (not isinstance(first_arm.get("rom_sha256"), str) or
            first_arm["rom_sha256"] != expected_rom_sha or
            first_arm.get("rom_size_bytes") != expected_rom_size or
            first_arm.get("source_commit") != rom_identity.get("source_commit")):
        raise ValueError("calibration plan ROM identity differs from its committed prediction")

    source_commit = rom_identity.get("source_commit")
    source_hashes = rom_identity.get("source_sha256")
    if (not isinstance(source_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", source_commit) or
            not isinstance(source_hashes, dict) or
            not {"benchmarks/n64/rsp_dma_hide_probe/Makefile",
                 "benchmarks/n64/rsp_dma_hide_probe/generate.py",
                 "benchmarks/n64/rsp_dma_hide_probe/main.c"}.issubset(source_hashes) or
            not any(path.endswith(".S") for path in source_hashes)):
        raise ValueError("calibration prediction has no complete source-commit binding")
    _git(repo, "cat-file", "-e", f"{source_commit}^{{commit}}")
    for path, expected in source_hashes.items():
        actual = _sha(_committed_blob(repo, source_commit, path)) if isinstance(path, str) else None
        if (not isinstance(path, str) or not isinstance(expected, str) or
                not ROM_SHA256_RE.fullmatch(expected) or actual != expected):
            raise ValueError(f"calibration ROM source does not match source commit: {path} "
                             f"(expected {expected}, got {actual})")

    basis = prediction.get("basis")
    if not isinstance(basis, dict) or basis.get("evidence") != "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED":
        raise ValueError("calibration prediction has no explicitly physical evidence basis")
    for label, path_key, sha_key in (
            ("calibration source data", "source_data_path", "source_data_sha256"),
            ("calibration source model", "source_model_path", "source_model_sha256")):
        path = basis.get(path_key)
        expected = basis.get(sha_key)
        if (not isinstance(path, str) or not isinstance(expected, str) or
                not ROM_SHA256_RE.fullmatch(expected) or
                _sha(_committed_blob(repo, commit, path)) != expected):
            raise ValueError(f"committed {label} does not match prediction provenance")
    source_data = _json_object(_committed_blob(repo, commit, basis["source_data_path"]),
                               "calibration physical source data")
    prior = basis.get("source_sessions")
    source_roms = source_data.get("roms")
    source_rom = source_roms.get("hide") if isinstance(source_roms, dict) else None
    source_sessions = source_rom.get("sessions") if isinstance(source_rom, dict) else None
    if not isinstance(prior, list) or len(prior) != 2 or not isinstance(source_sessions, dict):
        raise ValueError("calibration prediction must cite two same-ROM physical sessions")
    if (source_rom.get("rom_sha256") != expected_rom_sha or
            not isinstance(source_rom.get("probe_commit"), str) or
            not rom_identity["source_commit"].startswith(source_rom["probe_commit"])):
        raise ValueError("calibration ROM/source commit differs from the cited physical data")
    means = []
    cis = []
    for item in prior:
        if not isinstance(item, dict) or not isinstance(item.get("run"), str):
            raise ValueError("calibration prediction has a malformed source session")
        session = source_sessions.get(item["run"])
        cause = (session.get("cause_deltas", {}).get("1KiB_transfer_exposure_pf_minus_pf8")
                 if isinstance(session, dict) else None)
        if (not isinstance(cause, dict) or item.get("mean_rsp_clk") != cause.get("mean_rsp_clk") or
                item.get("ci95_rsp_clk") != cause.get("ci95_rsp_clk")):
            raise ValueError("calibration source-session summary differs from committed physical data")
        means.append(float(item["mean_rsp_clk"]))
        cis.append(float(item["ci95_rsp_clk"]))
    measurement = prediction.get("measurement")
    band = measurement.get("prediction") if isinstance(measurement, dict) else None
    if not isinstance(band, dict):
        raise ValueError("calibration prediction has no frozen numeric band")
    if first_arm.get("frozen_band") != band:
        raise ValueError("calibration plan band differs from the committed prediction")
    expected_point = sum(means) / len(means)
    expected_low = math.floor((min(means) - max(cis) - 4.0) * 10.0 + 1e-9) / 10.0
    expected_high = math.ceil((max(means) + max(cis) + 4.0) * 10.0 - 1e-9) / 10.0
    if (band.get("point") != expected_point or band.get("low") != expected_low or
            band.get("high") != expected_high):
        raise ValueError("calibration prediction band is not the frozen source-derived interval")

    commit_time = _utc(_git(repo, "show", "-s", "--format=%cI", commit).decode().strip(),
                       "prediction commit time")
    if commit_time >= run_started:
        raise ValueError("calibration prediction commit does not precede the physical run")
    return prediction, prediction_sha, _sha(plan_raw), _sha(candidate_raw)


def _fields(line: str, label: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for part in line.split(",")[2:]:
        if "=" not in part:
            raise ValueError(f"malformed {label} field")
        key, value = part.split("=", 1)
        if not key or key in result:
            raise ValueError(f"duplicate or empty {label} field")
        result[key] = value
    return result


def _expected_sequence():
    for fixture in range(FIXTURES):
        for arm in ARMS:
            for tiles in LENGTHS:
                for trial, variant in enumerate((0, arm, arm, 0)):
                    yield fixture, arm, trial, variant, tiles


def _parse_capture(raw: bytes, rom_sha: str) -> list[dict]:
    try:
        lines = raw.decode("utf-8", errors="strict").splitlines()
    except UnicodeError as exc:
        raise ValueError(f"cannot read physical calibration capture: {exc}") from exc
    physical_headers = [line for line in lines if line == "PHYSICAL-CONSOLE-CAPTURE; UNREVIEWED"]
    if len(physical_headers) != 1:
        raise ValueError("capture must contain one physical-console attestation header")
    digests = [line.split("=", 1)[1] for line in lines if line.startswith("ROM_SHA256=")]
    if len(digests) != 1 or not ROM_SHA256_RE.fullmatch(digests[0]) or digests[0] != rom_sha:
        raise ValueError("capture ROM_SHA256 does not match the preregistered ROM")
    starts = [line for line in lines if line.startswith("T64RSP,START,")]
    dones = [line for line in lines if line.startswith("T64RSP,DONE,")]
    if len(starts) != 1 or dones != ["T64RSP,DONE,ok=1"]:
        raise ValueError("capture must contain one valid START and successful DONE marker")
    start = _fields(starts[0], "START")
    if (start.get("version"), start.get("clock_count_hz_nominal"),
            start.get("rsp_hz_nominal"), start.get("mac_per_tile"),
            start.get("fixture_count"), start.get("mode")) != (
            "2", "46875000", "62500000", "2048", "4", "SP_DMA_HIDE_ARMS"):
        raise ValueError("capture START does not match the preregistered anchor contract")

    rows = []
    for line in lines:
        if not line.startswith("T64RSP,SAMPLE,"):
            continue
        fields = _fields(line, "SAMPLE")
        try:
            row = {key: int(fields[key], 10) for key in
                   ("fixture", "phase", "trial", "variant", "tiles", "ticks", "errors", "dmabad")}
        except (KeyError, ValueError) as exc:
            raise ValueError("capture sample has an invalid integer field") from exc
        row["hash"] = fields.get("hash", "")
        if (row["ticks"] <= 0 or row["ticks"] > 0xFFFFFFFF or row["errors"] != 0 or
                row["dmabad"] != 0 or not re.fullmatch(r"[0-9a-f]{8}", row["hash"])):
            raise ValueError("capture sample has invalid ticks, errors, DMA proof, or output hash")
        rows.append(row)
    actual = [(r["fixture"], r["phase"], r["trial"], r["variant"], r["tiles"]) for r in rows]
    if actual != list(_expected_sequence()):
        raise ValueError(f"capture must contain exactly 384 ordered ABBA samples; got {len(rows)}")
    hashes: dict[int, set[str]] = defaultdict(set)
    for row in rows:
        hashes[row["fixture"]].add(row["hash"])
    if any(len(hashes[fixture]) != 1 for fixture in range(FIXTURES)):
        raise ValueError("capture output hash changed within a deterministic fixture")
    return rows


def _score(rows: list[dict], prediction: dict) -> dict:
    def slope(fixture: int, variant: int) -> float:
        medians = {}
        for tiles in (LENGTHS[0], LENGTHS[-1]):
            samples = [row["ticks"] for row in rows
                       if row["fixture"] == fixture and row["variant"] == variant and
                       row["tiles"] == tiles]
            if len(samples) != 2:
                raise ValueError("calibration slope requires the preregistered ABBA pair")
            medians[tiles] = statistics.median(samples)
        return (medians[LENGTHS[-1]] - medians[LENGTHS[0]]) / (LENGTHS[-1] - LENGTHS[0])

    per_fixture = []
    slope_rows = []
    for fixture in range(FIXTURES):
        pf8 = slope(fixture, 1)
        pf = slope(fixture, 2)
        delta_ticks = pf - pf8
        per_fixture.append(delta_ticks * 4.0 / 3.0)
        slope_rows.append({"fixture": fixture, "pf8_cp0_ticks_per_tile": pf8,
                           "pf_cp0_ticks_per_tile": pf,
                           "pf_minus_pf8_rsp_clk_per_tile": delta_ticks * 4.0 / 3.0})
    observed = statistics.mean(per_fixture)
    ci95 = T95_DF3 * statistics.stdev(per_fixture) / math.sqrt(FIXTURES)
    band = prediction["measurement"]["prediction"]
    return {
        "metric": "mean fixture-wise (pf slope - pf8 slope), CP0 Count ticks multiplied by 4/3",
        "unit": "nominal RSP clocks per 2048-MAC tile",
        "per_fixture": slope_rows,
        "observed_mean": observed,
        "ci95_fixture_spread": ci95,
        "frozen_band": {"low": band["low"], "point": band["point"], "high": band["high"]},
        "within_frozen_band": band["low"] <= observed <= band["high"],
        "interpretation": "CP0 Count wall converted to nominal RSP-clock equivalents; not an RSP issue-cycle counter",
    }


def verify(run_json: Path, rom: Path, repo_root: Path, capture: Path) -> dict:
    run = _load_run(run_json, rom)
    capture_bytes = validate_runner_capture_binding(capture, run)
    run_started = _utc(run["started_utc"], "started_utc")
    pin = run["repo_pin"]["commit"]
    prediction, prediction_sha, plan_sha, candidate_sha = _committed_inputs(
        repo_root, pin, rom, run_started)
    rows = _parse_capture(capture_bytes, run["rom_sha256"])
    score = _score(rows, prediction)
    return {
        "schema": "tensor64.q6-calibration-verifier-receipt.v1",
        "status": "PASS",
        "classification": "STRICT_CALIBRATION_GRADE_PHYS",
        "purpose": PURPOSE,
        "rom_sha256": run["rom_sha256"],
        "rom_size": run["rom_size"],
        "runner_session_id": run["runner_session_id"],
        "capture_sha256": run["capture_sha256"],
        "run_repo_commit": pin,
        "prediction_path": PREDICTION_REL.as_posix(),
        "prediction_sha256": prediction_sha,
        "calibration_plan_sha256": plan_sha,
        "candidate_prediction_sha256": candidate_sha,
        "prediction_committed_before_run": True,
        "sample_count": len(rows),
        "errors": 0,
        "dma_proof_failures": 0,
        "output_hashes_stable_per_fixture": True,
        "score": score,
        "candidate_prediction_status": "NOT_REGISTERABLE",
        "candidate_run_unlocked": False,
        "warning": "This repeat validates one existing physical SP-DMA anchor and the calibration evidence path; it prices no production-Q6 primitive or schedule.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-json", type=Path, required=True)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = verify(args.run_json, args.rom, args.repo_root, args.capture)
    except (OSError, ValueError) as exc:
        result = {"schema": "tensor64.q6-calibration-verifier-receipt.v1",
                  "status": "REJECTED", "reason": str(exc)}
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2), file=sys.stderr)
        return 2
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
