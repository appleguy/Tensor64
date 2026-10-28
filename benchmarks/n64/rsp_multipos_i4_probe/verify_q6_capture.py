#!/usr/bin/env python3
"""Strictly verify a runner-backed Q6 USB or T64MBOX1 v2 capture offline."""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from analyze_q6_log import expected_rows, analyze, median_ticks
from runner_capture_binding import validate_runner_capture_binding


M_VALUES = (1, 2, 4, 8)
SCHEDULES = ("A", "S", "N")
ADDRESS_KEYS = ("codes", "scales", "acts", "metadata", "outputs")
START_ADDRESS_FIELDS = {
    "codes": "addr_codes",
    "scales": "addr_scales",
    "acts": "addr_acts",
    "metadata": "addr_metadata",
    "outputs": "addr_outputs",
}
ROM_REL = Path("benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6_candidate.z64")
MANIFEST_REL = Path("benchmarks/n64/rsp_multipos_i4_probe/q6_build_manifest.json")
GOLDEN_REL = Path("benchmarks/n64/rsp_multipos_i4_probe/q6_expected_output_hashes.json")
EVENT_PLAN_REL = Path("codesign/event_sim/q6_multiposition_event_plan_v1.json")
PREDICTION_REL = Path("codesign/event_sim/q6_multiposition_prediction_v1.json")
REQUIRED_BUILD_SOURCES = {
    "benchmarks/n64/rsp_multipos_i4_probe/main_q6.c",
    "benchmarks/n64/rsp_multipos_i4_probe/rsp_multipos_q6.S",
    "benchmarks/n64/rsp_multipos_i4_probe/q6_contract.h",
    "benchmarks/n64/rsp_multipos_i4_probe/q6_mailbox_wire.h",
    "benchmarks/n64/rsp_multipos_i4_probe/q6_mailbox_writer.h",
    "benchmarks/n64/rsp_multipos_i4_probe/q6_expected_output_hashes.json",
    "benchmarks/n64/rsp_multipos_i4_probe/q6_candidate_contract.json",
    "benchmarks/n64/rdram_ras_probe/t64_stack_entry.S",
}
RUNNER_SUCCESS = {"complete", "mailbox-recovered"}


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git(repo: Path, *args: str) -> bytes:
    try:
        result = subprocess.run(["git", "-C", str(repo), *args], check=True,
                                capture_output=True)
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"cannot read committed repository evidence: {args[0]}") from exc
    return result.stdout


def _committed_blob(repo: Path, commit: str, path: str) -> bytes:
    return _git(repo, "show", f"{commit}:{path}")


def _utc(value: object, label: str) -> datetime:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"runner run.json has an empty {label}")
    try:
        result = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"runner run.json has invalid {label}") from exc
    if result.tzinfo is None or result.utcoffset() != timedelta(0):
        raise ValueError(f"runner run.json {label} must be UTC")
    return result


def _committed_prediction(repo: Path, commit: str, path: str,
                          manifest_bytes: bytes, rom_sha256: str,
                          run_started: datetime) -> tuple[dict, str]:
    raw = _committed_blob(repo, commit, path)
    digest = _sha(raw)
    try:
        prediction = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("committed Tick prediction is not valid JSON") from exc
    if not isinstance(prediction, dict):
        raise ValueError("committed Tick prediction must be an object")
    if prediction.get("status") != "REGISTERED" or prediction.get("registration_eligible") is not True:
        raise ValueError("committed Tick prediction is NOT_REGISTERABLE")
    if prediction.get("schema") != "tensor64.q6-tick-prediction.v1":
        raise ValueError("committed Tick prediction has an unsupported schema")
    if prediction.get("rom_sha256") != rom_sha256:
        raise ValueError("Tick prediction does not bind the candidate ROM")
    if prediction.get("build_manifest_sha256") != _sha(manifest_bytes):
        raise ValueError("Tick prediction does not bind the committed Q6 build manifest")
    event_plan_raw = _committed_blob(repo, commit, EVENT_PLAN_REL.as_posix())
    if prediction.get("event_plan_sha256") != _sha(event_plan_raw):
        raise ValueError("Tick prediction does not bind the committed Q6 event plan")
    try:
        event_plan = json.loads(event_plan_raw)
    except json.JSONDecodeError as exc:
        raise ValueError("committed Q6 event plan is invalid JSON") from exc
    if not isinstance(event_plan, dict):
        raise ValueError("committed Q6 event plan must be a JSON object")
    if (event_plan.get("status") != "REGISTERABLE" or
            event_plan.get("registration_eligible") is not True):
        raise ValueError("committed Q6 event plan is NOT_REGISTERABLE")

    address_binding = prediction.get("address_binding")
    if (not isinstance(address_binding, dict) or
            address_binding.get("schema") != "tensor64.q6-address-binding.v1" or
            address_binding.get("method") != "exact_build_manifest_physical24" or
            address_binding.get("buffers_physical24") != manifest_bytes_to_addresses(manifest_bytes)):
        raise ValueError("Tick prediction does not bind the exact Q6 PhysicalAddr tuple")

    commit_at = _utc(_git(repo, "show", "-s", "--format=%cI", commit).decode().strip(),
                     "prediction commit time")
    if commit_at >= run_started:
        raise ValueError("Tick prediction commit does not precede the physical run")

    predictions = prediction.get("predictions")
    if not isinstance(predictions, dict):
        raise ValueError("registered Tick prediction has no schedule bands")
    for m in M_VALUES:
        row = predictions.get(str(m))
        if not isinstance(row, dict):
            raise ValueError(f"Tick prediction is missing M={m}")
        for schedule in SCHEDULES:
            band = row.get(schedule)
            if not isinstance(band, dict):
                raise ValueError(f"Tick prediction is missing M={m} schedule={schedule}")
            low, point, high = band.get("low_ticks"), band.get("point_ticks"), band.get("high_ticks")
            if any(type(value) is not int for value in (low, point, high)) or not (0 < low <= point <= high):
                raise ValueError(f"invalid Tick prediction band for M={m} schedule={schedule}")
    return prediction, digest


def _load_goldens(repo: Path, commit: str, manifest: dict) -> dict:
    raw = _committed_blob(repo, commit, GOLDEN_REL.as_posix())
    if manifest["source_sha256"].get(GOLDEN_REL.as_posix()) != _sha(raw):
        raise ValueError("committed output goldens do not match the Q6 build manifest")
    doc = json.loads(raw)
    if (not isinstance(doc, dict) or doc.get("schema") != "tensor64.q6-output-hashes.v1" or
            doc.get("fixture_count") != 4):
        raise ValueError("unsupported committed Q6 output-hash manifest")
    return doc


def _load_build_manifest(repo: Path, commit: str, rom: Path, run: dict) -> tuple[dict, bytes]:
    raw = _committed_blob(repo, commit, MANIFEST_REL.as_posix())
    try:
        manifest = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("committed Q6 build manifest is invalid JSON") from exc
    if not isinstance(manifest, dict) or manifest.get("schema") != "tensor64.q6-build-manifest.v1":
        raise ValueError("committed Q6 build manifest has an unsupported schema")
    sources = manifest.get("source_sha256")
    if not isinstance(sources, dict) or not REQUIRED_BUILD_SOURCES.issubset(sources):
        raise ValueError("Q6 build manifest is missing required source hashes")
    for path, expected in sources.items():
        if not isinstance(path, str) or not isinstance(expected, str) or not re.fullmatch(r"[0-9a-f]{64}", expected):
            raise ValueError("Q6 build manifest contains an invalid source hash")
        if _sha(_committed_blob(repo, commit, path)) != expected:
            raise ValueError(f"committed Q6 source does not match build manifest: {path}")

    artifact = manifest.get("rom")
    if not isinstance(artifact, dict):
        raise ValueError("Q6 build manifest has no ROM identity")
    rom_sha = _sha(rom.read_bytes())
    if (artifact.get("path") != ROM_REL.as_posix() or artifact.get("sha256") != rom_sha or
            type(artifact.get("size_bytes")) is not int or artifact["size_bytes"] != rom.stat().st_size or
            run.get("rom_sha256") != rom_sha or run.get("rom_size") != rom.stat().st_size):
        raise ValueError("runner ROM does not match the committed Q6 build manifest")
    for name in ("elf_sha256", "rsp_object_sha256"):
        if not isinstance(manifest.get(name), str) or not re.fullmatch(r"[0-9a-f]{64}", manifest[name]):
            raise ValueError(f"Q6 build manifest has no valid {name}")
    overlay = manifest.get("rsp_overlay")
    if (not isinstance(overlay, dict) or
            not isinstance(overlay.get("elf_sha256"), str) or
            not re.fullmatch(r"[0-9a-f]{64}", overlay["elf_sha256"]) or
            type(overlay.get("elf_size_bytes")) is not int):
        raise ValueError("Q6 build manifest has no linked RSP overlay identity")
    for section in ("text", "dmem"):
        value = overlay.get(section)
        if (not isinstance(value, dict) or not isinstance(value.get("sha256"), str) or
                not re.fullmatch(r"[0-9a-f]{64}", value["sha256"]) or
                type(value.get("size_bytes")) is not int or value["size_bytes"] <= 0):
            raise ValueError(f"Q6 build manifest has no valid RSP {section} section identity")
    link_map = manifest.get("link_map")
    if (not isinstance(link_map, dict) or
            link_map.get("path") != "benchmarks/n64/rsp_multipos_i4_probe/obj_q6/rsp_multipos_q6_candidate.map" or
            not isinstance(link_map.get("sha256"), str) or
            not re.fullmatch(r"[0-9a-f]{64}", link_map["sha256"])):
        raise ValueError("Q6 build manifest has no linked main-buffer map identity")
    addresses = manifest.get("runtime_buffers_physical24")
    if (not isinstance(addresses, dict) or set(addresses) != set(ADDRESS_KEYS) or
            any(type(addresses[key]) is not int or not 0 <= addresses[key] < (1 << 24) or
                addresses[key] & 0x0F for key in ADDRESS_KEYS)):
        raise ValueError("Q6 build manifest has no valid PhysicalAddr buffer tuple")
    return manifest, raw


def manifest_bytes_to_addresses(raw: bytes) -> dict:
    try:
        manifest = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError("Q6 build manifest is invalid while binding addresses") from exc
    addresses = manifest.get("runtime_buffers_physical24") if isinstance(manifest, dict) else None
    return addresses if isinstance(addresses, dict) else {}


def _load_run(run_json: Path, rom: Path) -> dict:
    try:
        run = json.loads(run_json.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read runner run.json: {exc}") from exc
    if not isinstance(run, dict):
        raise ValueError("runner run.json must be a JSON object")

    # Reuse the offline analyzer's complete standard-runner field and upload checks.
    from analyze_q6_log import _validate_run_json
    expected_sha = _sha(rom.read_bytes())
    run = _validate_run_json(run_json, rom=rom, rom_sha256=expected_sha)
    if run.get("purpose") != "32x512 production-Q6 candidate":
        raise ValueError("runner run.json purpose is not the production-Q6 candidate")
    token = run.get("q6_run_token")
    if not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{16}", token):
        raise ValueError("runner run.json has no valid Q6 START run token")
    return run


def _parse_start(lines: list[str], run: dict, addresses: dict) -> dict:
    starts = [line for line in lines if line.startswith("T64MPQ,START,")]
    if len(starts) != 1:
        raise ValueError("Q6 USB capture must contain one START identity line")
    from analyze_q6_log import _fields
    start = _fields(starts[0])
    if (start.get("version"), start.get("rows"), start.get("columns"),
            start.get("commands_per_sample"), start.get("scope")) != (
            "2", "32", "512", "8",
            "first_rspq_write_through_rspq_wait_after_output_dma"):
        raise ValueError("unsupported Q6 guest START contract")
    token = start.get("run_token")
    if (not isinstance(token, str) or not re.fullmatch(r"[0-9a-f]{16}", token) or
            token != run.get("q6_run_token")):
        raise ValueError("guest START run token does not match the runner run token")
    observed = {}
    for key, field in START_ADDRESS_FIELDS.items():
        value = start.get(field)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{6}", value):
            raise ValueError(f"guest START is missing valid {field}")
        observed[key] = int(value, 16)
    if observed != addresses:
        raise ValueError("guest START PhysicalAddr address tuple differs from committed Tick prediction")
    return {"run_token": token, "buffers_physical24": observed}


def _parse_usb(capture: Path, capture_bytes: bytes, rom: Path, run_json: Path, run: dict,
               goldens: dict, addresses: dict) -> tuple[dict, dict]:
    if run["status"] != "complete":
        raise ValueError("USB capture requires runner status complete")
    try:
        text = capture_bytes.decode("utf-8", errors="strict")
    except UnicodeError as exc:
        raise ValueError(f"cannot read guest USB capture: {exc}") from exc
    lines = text.splitlines()
    start_info = _parse_start(lines, run, addresses)
    dones = [line for line in lines if line.startswith("T64MPQ,DONE,")]
    save_markers = [line for line in lines if line == "T64BENCH,SAVE_DMA_COMPLETE,DONE"]
    if len(dones) != 1 or len(save_markers) != 1:
        raise ValueError("USB capture lacks unique Q6 and standard runner completion markers")
    if any(line.startswith("T64MPQ,FAIL,") for line in lines):
        raise ValueError("guest USB capture reports a Q6 failure")

    from analyze_q6_log import _fields
    done = _fields(dones[0])
    if done != {"ok": "1", "samples": "128", "mailbox": "1"}:
        raise ValueError("guest USB capture has failed or incomplete Q6 DONE")

    rows = []
    for line in lines:
        if not line.startswith("T64MPQ,SAMPLE,"):
            continue
        fields = _fields(line)
        try:
            row = {key: int(fields[key], 0) for key in
                   ("fixture", "m", "trial", "commands", "ticks", "errors")}
        except (KeyError, ValueError) as exc:
            raise ValueError("malformed Q6 sample row") from exc
        row["schedule"] = fields.get("schedule")
        row["hash"] = fields.get("hash", "")
        if (row["fixture"] not in range(4) or row["m"] not in M_VALUES or
                row["commands"] != 8 or row["ticks"] <= 0 or row["errors"] != 0 or
                row["schedule"] not in SCHEDULES or
                not re.fullmatch(r"[0-9a-f]{8}", row["hash"])):
            raise ValueError(f"invalid Q6 sample row: {row}")
        rows.append(row)

    expected = list(expected_rows())
    actual = [(r["fixture"], r["m"], r["schedule"], r["trial"]) for r in rows]
    if actual != expected:
        raise ValueError(f"Q6 USB samples are incomplete, duplicate, or out of order: {len(rows)}")

    per_fixture: dict[tuple[int, int, str], set[str]] = {}
    values: dict[tuple[int, str], list[int]] = {}
    for row in rows:
        m, fixture, schedule = row["m"], row["fixture"], row["schedule"]
        key = (fixture, m, schedule)
        per_fixture.setdefault(key, set()).add(row["hash"])
        expected_hash = (goldens["by_m"][str(m)]["zero"] if schedule == "N"
                         else goldens["by_m"][str(m)]["fixtures"][fixture])
        if row["hash"] != expected_hash:
            raise ValueError(f"guest output hash disagrees with committed oracle: {key}")
        values.setdefault((m, schedule), []).append(row["ticks"])
    if any(len(hashes) != 1 for hashes in per_fixture.values()):
        raise ValueError("Q6 output hash changed across trials for a fixture/schedule")

    summary = {
        str(m): {schedule: median_ticks(values[(m, schedule)])
                 for schedule in SCHEDULES}
        for m in M_VALUES
    }
    analyzer = analyze(capture, rom=rom, run_json=run_json,
                       capture_bytes=capture_bytes)
    return summary, {
        "capture_kind": "usb",
        **start_info,
        "sample_count": len(rows),
        "guest_status": "success",
        "output_correctness": "all 128 sample hashes match the committed independent host-oracle manifest",
        "analyzer_sample_count": analyzer["sample_count"],
        "capture_sha256": _sha(capture_bytes),
    }


def _record_words(raw: bytes, target: int) -> list[int]:
    if len(raw) != 192:
        raise ValueError("Q6 mailbox record must be exactly 192 bytes")
    words = [int.from_bytes(raw[i:i + 4], "big") for i in range(0, 192, 4)]
    if words[0:3] != [0x5436344D, 0x424F5831, 2]:
        raise ValueError("Q6 mailbox magic/version is invalid")
    if words[3] != 2:
        raise ValueError("Q6 mailbox sequence is invalid")
    if words[4] != target or words[5] != 192:
        raise ValueError("Q6 mailbox target/length is invalid")
    if words[10] != (2 ^ 0xC0DEC0DE) or words[11] != 0xFFFFFFFD:
        raise ValueError("Q6 mailbox sequence guard is invalid")
    if words[7:10] != [0xA5A55A5A, 0x13579BDF, 0x2468ACE0]:
        raise ValueError("Q6 mailbox fixed integrity patterns are invalid")
    digest = 2166136261
    for byte in raw[:188]:
        digest = ((digest ^ byte) * 16777619) & 0xFFFFFFFF
    if words[47] != digest:
        raise ValueError("Q6 mailbox checksum is invalid")
    if (words[14:16] != [0x53435632, 0x54424C32] or
            words[43:47] != [5, 4, 1, 0x51364D32]):
        raise ValueError("Q6 mailbox payload schema is invalid")
    token = (words[36] << 32) | words[37]
    addresses = words[38:43]
    if token == 0 or any(address == 0 or address >= (1 << 24) or address & 0x0F
                         for address in addresses):
        raise ValueError("Q6 mailbox run token or PhysicalAddr tuple is invalid")
    return words


def _aggregate_hash(hashes: list[str]) -> int:
    digest = 2166136261
    for value in hashes:
        number = int(value, 16)
        for byte in number.to_bytes(4, "big"):
            digest = ((digest ^ byte) * 16777619) & 0xFFFFFFFF
    return digest


def _parse_mailboxes(sram_path: Path, sdram_path: Path, run: dict, start_info: dict,
                     addresses: dict, goldens: dict) -> tuple[dict, dict]:
    if run["status"] != "mailbox-recovered":
        raise ValueError("mailbox captures require runner status mailbox-recovered")
    try:
        sram = _record_words(sram_path.read_bytes(), 0x08000000)
        sdram = _record_words(sdram_path.read_bytes(), 0x13F00000)
    except OSError as exc:
        raise ValueError(f"cannot read Q6 mailbox records: {exc}") from exc
    for index, (left, right) in enumerate(zip(sram, sdram)):
        if index not in (4, 47) and left != right:
            raise ValueError("SRAM and cart-SDRAM Q6 mailbox payloads disagree")
    mailbox_token = (sram[36] << 32) | sram[37]
    if (mailbox_token != int(run["q6_run_token"], 16) or
            mailbox_token != int(start_info["run_token"], 16)):
        raise ValueError("Q6 mailbox does not contain the fresh run token")
    mailbox_addresses = dict(zip(ADDRESS_KEYS, sram[38:43]))
    if (mailbox_addresses != start_info["buffers_physical24"] or
            mailbox_addresses != addresses):
        raise ValueError("Q6 mailbox PhysicalAddr address tuple differs from committed Tick prediction")
    sample_count = (sram[12] >> 4) & 0xFF
    status_flags = sram[12] & 0x0F
    failure_code = (sram[12] >> 12) & 0xFF
    if (sram[12] != ((128 << 4) | 0x0F) or sample_count != 128 or
            status_flags != 0x0F or failure_code != 0 or sram[13] != 0xFFFFFFFF):
        raise ValueError("Q6 mailbox records guest failure or incomplete coverage")

    summary: dict[str, dict[str, int]] = {}
    for index, m in enumerate(M_VALUES):
        base = 16 + index * 5
        values = {schedule: sram[base + i] for i, schedule in enumerate(SCHEDULES)}
        if any(type(value) is not int or value <= 0 for value in values.values()):
            raise ValueError(f"Q6 mailbox has an invalid median for M={m}")
        a_expected = _aggregate_hash(goldens["by_m"][str(m)]["fixtures"])
        n_expected = _aggregate_hash([goldens["by_m"][str(m)]["zero"]] * 4)
        if (sram[base + 3], sram[base + 4]) != (a_expected, n_expected):
            raise ValueError(f"Q6 mailbox output digest disagrees with committed oracle for M={m}")
        summary[str(m)] = values
    return summary, {
        "capture_kind": "mailbox-recovered",
        "run_token": f"{mailbox_token:016x}",
        "buffers_physical24": mailbox_addresses,
        "sample_count": sample_count,
        "guest_status": "success",
        "output_correctness": "Q6 mailbox digest matches committed independent host-oracle outputs for A/S and zero-output N",
        "mailbox_targets": ["0x08000000", "0x13f00000"],
        "mailbox_sequence": 2,
        "mailbox_sha256": {"sram": _sha(sram_path.read_bytes()),
                            "cart_sdram": _sha(sdram_path.read_bytes())},
    }


def _score(summary: dict, prediction: dict) -> dict:
    scored = {}
    for m in M_VALUES:
        scored[str(m)] = {}
        for schedule in SCHEDULES:
            band = prediction["predictions"][str(m)][schedule]
            value = summary[str(m)][schedule]
            scored[str(m)][schedule] = {
                "observed_ticks": value,
                "low_ticks": band["low_ticks"],
                "point_ticks": band["point_ticks"],
                "high_ticks": band["high_ticks"],
                "within_band": band["low_ticks"] <= value <= band["high_ticks"],
            }
    return scored


def verify(run_json: Path, rom: Path, repo_root: Path, prediction_path: Path,
           *, usb_capture: Path | None = None, sram_mailbox: Path | None = None,
           sdram_mailbox: Path | None = None) -> dict:
    mailbox_partial = (sram_mailbox is None) != (sdram_mailbox is None)
    mailbox_complete = sram_mailbox is not None and sdram_mailbox is not None
    if mailbox_partial or usb_capture is None:
        raise ValueError("provide the per-run USB capture and either no mailbox or both mailbox records")
    run = _load_run(run_json, rom)
    capture_bytes = validate_runner_capture_binding(usb_capture, run)
    pin = run["repo_pin"]["commit"]
    manifest, manifest_bytes = _load_build_manifest(repo_root, pin, rom, run)
    goldens = _load_goldens(repo_root, pin, manifest)
    prediction_rel = prediction_path.resolve().relative_to(repo_root.resolve()).as_posix()
    run_started = _utc(run["started_utc"], "started_utc")
    rom_sha = _sha(rom.read_bytes())
    prediction, prediction_sha = _committed_prediction(
        repo_root, pin, prediction_rel, manifest_bytes, rom_sha, run_started)
    addresses = prediction["address_binding"]["buffers_physical24"]

    if run["status"] == "complete":
        if mailbox_complete:
            raise ValueError("complete USB run cannot use mailbox recovery inputs")
        summary, capture_info = _parse_usb(usb_capture, capture_bytes, rom, run_json,
                                           run, goldens, addresses)
    else:
        if not mailbox_complete:
            raise ValueError("mailbox-recovered run requires both mailbox copies")
        try:
            partial_text = capture_bytes.decode("utf-8", errors="strict")
        except UnicodeError as exc:
            raise ValueError(f"cannot read mailbox-recovery USB sidecar: {exc}") from exc
        partial_lines = partial_text.splitlines()
        if any(line == "T64BENCH,SAVE_DMA_COMPLETE,DONE" for line in partial_lines):
            raise ValueError("mailbox-recovered run has the standard USB completion marker")
        if any(line.startswith("T64MPQ,FAIL,") for line in partial_lines):
            raise ValueError("guest USB sidecar reports a Q6 failure")
        start_info = _parse_start(partial_lines, run, addresses)
        summary, capture_info = _parse_mailboxes(
            sram_mailbox, sdram_mailbox, run, start_info, addresses, goldens)
        capture_info["usb_sidecar_sha256"] = _sha(capture_bytes)
    return {
        "schema": "tensor64.q6-strict-verifier-receipt.v1",
        "status": "PASS",
        "classification": "STRICT_ANALYZER_GRADE_PHYS" if capture_info["capture_kind"] == "usb"
                          else "STRICT_MAILBOX_RECOVERED_PHYS",
        "rom_sha256": rom_sha,
        "rom_size": rom.stat().st_size,
        "runner_session_id": run["runner_session_id"],
        "runner_capture_sha256": run["capture_sha256"],
        "run_repo_commit": pin,
        "build_identity": {
            "manifest_path": MANIFEST_REL.as_posix(),
            "manifest_sha256": _sha(manifest_bytes),
            "elf_sha256": manifest["elf_sha256"],
            "rsp_object_sha256": manifest["rsp_object_sha256"],
            "rsp_overlay": manifest["rsp_overlay"],
            "committed_source_files": len(manifest["source_sha256"]),
        },
        "prediction_path": prediction_rel,
        "prediction_sha256": prediction_sha,
        "prediction_committed_before_run": True,
        "capture": capture_info,
        "median_raw_cp0_ticks_by_M_and_schedule": summary,
        "prediction_score": _score(summary, prediction),
        "warning": "Verifier checks runner receipt, committed prediction/build identity, guest completion, full coverage, and independent host-oracle output hashes. Prediction bands are scored but an out-of-band valid capture remains evidence.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-json", type=Path, required=True)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--repo-root", type=Path,
                        default=Path(__file__).resolve().parents[3])
    parser.add_argument("--prediction", type=Path,
                        default=Path(__file__).resolve().parents[3] / PREDICTION_REL)
    parser.add_argument("--usb-capture", type=Path, required=True,
                        help="per-run USB capture; required for freshness in both completion paths")
    parser.add_argument("--sram-mailbox", type=Path)
    parser.add_argument("--sdram-mailbox", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = verify(args.run_json, args.rom, args.repo_root, args.prediction,
                        usb_capture=args.usb_capture, sram_mailbox=args.sram_mailbox,
                        sdram_mailbox=args.sdram_mailbox)
    except (OSError, ValueError) as exc:
        result = {"schema": "tensor64.q6-strict-verifier-receipt.v1",
                  "status": "REJECTED", "reason": str(exc)}
        args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result, indent=2), file=sys.stderr)
        return 2
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
