#!/usr/bin/env python3
"""Validate offline 32x512 Q6 multi-position captures; never accesses the console."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
from datetime import datetime, timedelta

from runner_capture_binding import validate_runner_capture_binding

MS = (1, 2, 4, 8)
TRIALS = 4
ABBA = ("A", "S", "S", "A")
SUCCESS_RUN_STATUSES = {"complete", "mailbox-recovered"}


def median_ticks(values):
    """Pooled integer median matching the guest mailbox's CP0 tick estimator."""
    if not values:
        raise ValueError("cannot summarize an empty Q6 sample group")
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) & 1:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle] + 1) // 2


def _fields(line: str) -> dict[str, str]:
    return dict(part.split("=", 1) for part in line.split(",")[2:])


def expected_rows():
    for fixture in range(4):
        for m in MS:
            for trial, abba_schedule in enumerate(ABBA):
                yield fixture, m, abba_schedule, trial
                yield fixture, m, "N", trial


def _validate_run_json(path: Path, *, rom: Path, rom_sha256: str) -> dict:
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
        "byte_for_byte_match", "teardown_reboot", "host_debug_listener", "q6_run_token",
        "runner_session_id", "capture_sha256", "capture_size_bytes",
    )
    missing = [key for key in required if key not in run]
    if missing:
        raise ValueError(f"runner run.json is missing required fields: {missing}")

    try:
        receipt_rom = Path(run["rom"])
        receipt_size = int(run["rom_size"])
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid runner ROM identity fields: {exc}") from exc
    if (not receipt_rom.is_absolute() or receipt_rom.resolve() != rom.resolve() or
            run["rom_sha256"] != rom_sha256 or receipt_size != rom.stat().st_size):
        raise ValueError("runner run.json ROM path/hash/size does not match --rom")

    pin = run["repo_pin"]
    if (not isinstance(pin, dict) or pin.get("schema") != "tensor64-sc64-pin-v1" or
            not isinstance(pin.get("commit"), str) or
            not re.fullmatch(r"[0-9a-f]{40}", pin["commit"]) or
            not isinstance(pin.get("guard"), str) or not pin["guard"].strip() or
            pin.get("all_modules_match") is not True):
        raise ValueError("runner run.json has no valid, clean repository pin")

    for key in ("purpose", "port_uri", "session_port", "status"):
        if not isinstance(run[key], str) or not run[key].strip():
            raise ValueError(f"runner run.json has an empty {key}")
    if not isinstance(run["q6_run_token"], str) or not re.fullmatch(r"[0-9a-f]{16}", run["q6_run_token"]):
        raise ValueError("runner run.json has no valid Q6 START run token")
    if run["status"] not in SUCCESS_RUN_STATUSES:
        raise ValueError(f"runner run.json status is not successful: {run['status']}")
    timestamps = {}
    for key in ("started_utc", "finished_utc"):
        value = run[key]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"runner run.json has an empty {key}")
        try:
            timestamps[key] = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError(f"runner run.json has invalid {key}") from exc
        if (timestamps[key].tzinfo is None or
                timestamps[key].utcoffset() != timedelta(0)):
            raise ValueError(f"runner run.json {key} must be UTC")
    if timestamps["started_utc"] > timestamps["finished_utc"]:
        raise ValueError("runner run.json finished_utc precedes started_utc")

    upload = run["upload"]
    readback = run["post_upload_readback"]
    listener = run["host_debug_listener"]
    if (not isinstance(upload, dict) or upload.get("returncode") != 0 or
            not isinstance(readback, dict) or readback.get("returncode") != 0 or
            readback.get("byte_for_byte_match") is not True or
            readback.get("sha256") != rom_sha256 or
            run["byte_for_byte_match"] is not True or
            not isinstance(run["upload_flags"], list) or
            run["teardown_reboot"] is not True or
            not isinstance(listener, dict) or listener.get("passive") is not True):
        raise ValueError("runner run.json does not confirm upload, readback, passive capture, and teardown")
    return run


def analyze(path: Path, *, rom: Path, run_json: Path,
            capture_bytes: bytes | None = None) -> dict:
    expected_sha = hashlib.sha256(rom.read_bytes()).hexdigest()
    run = _validate_run_json(run_json, rom=rom, rom_sha256=expected_sha)
    raw = validate_runner_capture_binding(path if capture_bytes is None else capture_bytes, run)
    try:
        lines = raw.decode("utf-8", errors="strict").splitlines()
    except UnicodeError as exc:
        raise ValueError(f"runner capture is not valid UTF-8: {exc}") from exc

    starts = [line for line in lines if line.startswith("T64MPQ,START,")]
    dones = [line for line in lines if line.startswith("T64MPQ,DONE,")]
    save_done = [line for line in lines if line == "T64BENCH,SAVE_DMA_COMPLETE,DONE"]
    if len(starts) != 1 or len(dones) != 1 or save_done != ["T64BENCH,SAVE_DMA_COMPLETE,DONE"]:
        raise ValueError("capture must contain one START and one successful DONE")
    done = _fields(dones[0])
    if (done.get("ok") != "1" or done.get("samples") != "128" or
            done.get("mailbox") != "1"):
        raise ValueError(f"capture has unsuccessful or incomplete guest completion: {done}")
    start = _fields(starts[0])
    if (start.get("rows"), start.get("columns"), start.get("k_groups"),
            start.get("commands_per_sample"), start.get("scope")) != (
            "32", "512", "8", "8",
            "first_rspq_write_through_rspq_wait_after_output_dma"):
        raise ValueError(f"unsupported candidate metadata: {start}")
    if start.get("run_token") != run["q6_run_token"]:
        raise ValueError("guest START run token does not match runner run.json")
    for key in ("addr_codes", "addr_scales", "addr_acts", "addr_metadata", "addr_outputs"):
        if not re.fullmatch(r"[0-9a-f]{6}", start.get(key, "")):
            raise ValueError(f"guest START has no valid {key} PhysicalAddr")

    rows = []
    for line in lines:
        if not line.startswith("T64MPQ,SAMPLE,"):
            continue
        f = _fields(line)
        row = {name: int(f[name], 0) for name in
               ("fixture", "m", "trial", "commands", "ticks", "errors")}
        row["schedule"] = f["schedule"]
        row["hash"] = f["hash"]
        if (row["commands"] != 8 or row["ticks"] <= 0 or row["errors"] != 0 or
                row["schedule"] not in ("A", "S", "N") or
                not re.fullmatch(r"[0-9a-f]{8}", row["hash"])):
            raise ValueError(f"invalid candidate sample: {row}")
        rows.append(row)

    actual = [(r["fixture"], r["m"], r["schedule"], r["trial"]) for r in rows]
    if actual != list(expected_rows()):
        raise ValueError(f"incomplete, duplicate, or out-of-order samples: {len(rows)}")

    hashes = defaultdict(set)
    values = defaultdict(list)
    for row in rows:
        hashes[(row["fixture"], row["m"], row["schedule"])].add(row["hash"])
        values[(row["fixture"], row["m"], row["schedule"])].append(row["ticks"])
    if any(len(hashes[(f, m, mode)]) != 1 for f in range(4) for m in MS for mode in ("A", "S", "N")):
        raise ValueError("output hash changed across repeated schedule samples")
    for f in range(4):
        for m in MS:
            if hashes[(f, m, "A")] != hashes[(f, m, "S")]:
                raise ValueError(f"A/S output hashes differ for fixture={f}, M={m}")

    pooled_values = defaultdict(list)
    for row in rows:
        pooled_values[(row["m"], row["schedule"])].append(row["ticks"])
    medians = {
        str(m): {schedule: median_ticks(pooled_values[(m, schedule)])
                 for schedule in ("A", "S", "N")}
        for m in MS
    }
    return {
        "evidence": "OFFLINE_CAPTURE_VALIDATION_ONLY",
        "rom_sha256": expected_sha,
        "runner_session_id": run["runner_session_id"],
        "capture_sha256": run["capture_sha256"],
        "run_repo_commit": run["repo_pin"]["commit"],
        "runner_run_json": str(run_json.resolve()),
        "sample_count": len(rows),
        "all_oracle_and_serial_production_checks_passed": True,
        "output_hashes_match_A_and_S": True,
        "median_raw_cp0_ticks_by_M_and_schedule": medians,
        "warning": "This parser is not the slice-02 run receipt or Tick verifier; physical acquisition belongs to t64-n64-runner.",
    }


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser()
    parser.add_argument("capture", type=Path)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--run-json", type=Path, required=True,
                        help="the standard t64-n64-runner run.json for this physical capture")
    args = parser.parse_args()
    print(json.dumps(analyze(args.capture, rom=args.rom, run_json=args.run_json), indent=2))
