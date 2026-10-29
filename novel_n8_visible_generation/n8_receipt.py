#!/usr/bin/env python3
"""Validate a long-run visible-generation receipt without SC64 access.

This parser is deliberately offline.  It consumes one immutable JSON receipt,
checks event ordering and identity, unwraps each short CP0 Count interval, and
accumulates those deltas in Python's wide integer type.  A parser pass on a
synthetic receipt is harness evidence only; it is not a PHYS result.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any

SCHEMA = "n8-visible-generation-receipt/v1"
MOD32 = 1 << 32
MAX_UNAMBIGUOUS_DELTA = (1 << 31) - 1
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
HEX_RE = re.compile(r"^(?:[0-9a-f]{2})*$")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_sha(value: Any) -> bool:
    return isinstance(value, str) and SHA256_RE.fullmatch(value) is not None


def _utc(value: Any) -> dt.datetime | None:
    if not isinstance(value, str):
        return None
    try:
        parsed = dt.datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return None
    return parsed.astimezone(dt.timezone.utc)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def validate_receipt(
    receipt: dict[str, Any],
    *,
    expected_run_id: str,
    expected_run_nonce: str,
) -> dict[str, Any]:
    """Return a durable summary, retaining all parser and guest failures."""
    failures: list[dict[str, str]] = []

    def fail(code: str, detail: str) -> None:
        failures.append({"code": code, "detail": detail})

    if not isinstance(receipt, dict):
        return {
            "schema": "n8-visible-generation-summary/v1",
            "accepted": False,
            "classification": "FAIL",
            "failure_codes": ["receipt_not_object"],
            "failures": [{"code": "receipt_not_object", "detail": "receipt root must be an object"}],
        }

    if receipt.get("schema") != SCHEMA:
        fail("schema_version", f"expected {SCHEMA!r}")

    run = receipt.get("run")
    if not isinstance(run, dict):
        run = {}
        fail("run_metadata_missing", "run object is required")

    run_id = run.get("run_id")
    nonce = run.get("run_nonce")
    if not isinstance(expected_run_id, str) or not expected_run_id:
        fail("expected_run_identity_missing", "caller must supply the expected run ID")
    elif run_id != expected_run_id:
        fail("stale_run_id", "receipt run_id differs from the fresh run ID supplied to the parser")
    if not isinstance(expected_run_nonce, str) or not expected_run_nonce:
        fail("expected_run_identity_missing", "caller must supply the expected run nonce")
    elif nonce != expected_run_nonce:
        fail("stale_run_nonce", "receipt run_nonce differs from the fresh nonce supplied to the parser")
    configuration = run.get("configuration")
    if not isinstance(configuration, dict):
        configuration = {}
        fail("run_configuration_missing", "run.configuration is required")
    telemetry_mode = configuration.get("telemetry_mode")
    display_mode = configuration.get("display_mode")
    if telemetry_mode not in {"sparse", "dense"} or display_mode not in {"on", "off"}:
        fail("run_configuration_invalid", "telemetry_mode must be sparse/dense and display_mode on/off")
    if not isinstance(run.get("arm"), str) or not run.get("arm"):
        fail("run_configuration_invalid", "run.arm is required")
    if not isinstance(run.get("pair_id"), str) or not run.get("pair_id"):
        fail("run_configuration_invalid", "run.pair_id is required")
    if not _is_int(configuration.get("rng_seed")) or configuration.get("rng_seed", -1) < 0:
        fail("run_configuration_invalid", "configuration.rng_seed must be a non-negative integer")

    evidence = receipt.get("evidence")
    if not isinstance(evidence, dict):
        evidence = {}
        fail("evidence_metadata_missing", "evidence object is required")
    label = evidence.get("label")
    synthetic = evidence.get("synthetic")
    residuals = evidence.get("residuals")
    if label not in {"HOST", "EMU", "SIM", "PHYS", "ANALYTIC"}:
        fail("evidence_label", "label must be HOST, EMU, SIM, PHYS, or ANALYTIC")
    if not isinstance(synthetic, bool):
        fail("synthetic_flag", "evidence.synthetic must be boolean")
    if not isinstance(residuals, list) or not residuals or not all(isinstance(x, str) and x for x in residuals):
        fail("unclean_residuals", "UNCLEAN residual list must be non-empty")
    if evidence.get("cleanliness") != "UNCLEAN":
        fail("cleanliness_label", "all candidate/data evidence must remain UNCLEAN")
    if label == "PHYS" and synthetic is False and run.get("arm") != f"{telemetry_mode}_display_{display_mode}":
        fail("run_configuration_invalid", "arm label does not match telemetry/display configuration")

    started = _utc(run.get("started_utc"))
    created = _utc(receipt.get("receipt_created_utc"))
    teardown_created = _utc(receipt.get("teardown", {}).get("completed_utc")) if isinstance(receipt.get("teardown"), dict) else None
    if started is None or created is None:
        fail("receipt_timestamps", "run.started_utc and receipt_created_utc must be timezone-aware UTC timestamps")
    elif created < started:
        fail("receipt_timestamps", "receipt_created_utc precedes run.started_utc")
    if teardown_created is not None and created is not None and teardown_created > created:
        fail("receipt_timestamps", "receipt_created_utc precedes teardown.completed_utc")

    pins = receipt.get("pins")
    if not isinstance(pins, dict):
        pins = {}
        fail("artifact_pins_missing", "pins object is required")
    required_hash_paths = (
        ("rom", "sha256"),
        ("elf", "sha256"),
        ("model", "sha256"),
        ("tokenizer", "sha256"),
        ("n2_schedule", "sha256"),
        ("n4_policy", "sha256"),
        ("quality_export", "sha256"),
        ("quality_screen", "sha256"),
        ("prompt_set", "sha256"),
        ("park_rom", "sha256"),
        ("hardware_profile", "sha256"),
    )
    for group, key in required_hash_paths:
        item = pins.get(group)
        if not isinstance(item, dict) or not _is_sha(item.get(key)):
            fail("artifact_pin_invalid", f"pins.{group}.{key} must be a lowercase SHA-256")
    for group, key in (("n2_schedule", "issue"), ("n4_policy", "issue"), ("quality_export", "export_id"), ("quality_screen", "screen_id"), ("n4_policy", "policy_id")):
        item = pins.get(group)
        if not isinstance(item, dict) or not isinstance(item.get(key), str) or not item.get(key):
            fail("artifact_pin_invalid", f"pins.{group}.{key} is required")
    hardware_profile = pins.get("hardware_profile") if isinstance(pins.get("hardware_profile"), dict) else {}
    if not isinstance(hardware_profile.get("profile_id"), str) or not hardware_profile.get("profile_id"):
        fail("artifact_pin_invalid", "pins.hardware_profile.profile_id is required")
    if isinstance(pins.get("runtime_source"), dict):
        commit = pins["runtime_source"].get("commit")
        if not isinstance(commit, str) or re.fullmatch(r"[0-9a-f]{40}", commit) is None:
            fail("artifact_pin_invalid", "pins.runtime_source.commit must be a full lowercase Git commit")
    else:
        fail("artifact_pin_invalid", "pins.runtime_source.commit is required")
    quality_export = pins.get("quality_export") if isinstance(pins.get("quality_export"), dict) else {}
    quality_screen = pins.get("quality_screen") if isinstance(pins.get("quality_screen"), dict) else {}
    model_pin = pins.get("model") if isinstance(pins.get("model"), dict) else {}
    tokenizer_pin = pins.get("tokenizer") if isinstance(pins.get("tokenizer"), dict) else {}
    if quality_export.get("model_sha256") != model_pin.get("sha256"):
        fail("quality_export_mismatch", "quality export must name the exact pinned model SHA-256")
    if quality_export.get("tokenizer_sha256") != tokenizer_pin.get("sha256"):
        fail("quality_export_mismatch", "quality export must name the exact pinned tokenizer SHA-256")
    if quality_screen.get("tested_export_id") != quality_export.get("export_id"):
        fail("quality_screen_mismatch", "active quality screen must test this exact export_id")
    if quality_screen.get("status") != "pass":
        fail("quality_screen_mismatch", "active quality screen status must be pass for the same export")

    prompt = receipt.get("prompt")
    if not isinstance(prompt, dict):
        prompt = {}
        fail("prompt_metadata_missing", "prompt object is required")
    if prompt.get("role") != "public":
        fail("prompt_role", "only public prompts are admissible")
    if not isinstance(prompt.get("prompt_id"), str) or not prompt.get("prompt_id"):
        fail("prompt_metadata_missing", "prompt_id is required")
    if not _is_sha(prompt.get("sha256")):
        fail("prompt_metadata_missing", "prompt SHA-256 is required")
    if not _is_int(prompt.get("utf8_bytes")) or prompt.get("utf8_bytes", -1) < 0:
        fail("prompt_metadata_missing", "prompt.utf8_bytes must be a non-negative integer")

    clock = run.get("clock")
    if not isinstance(clock, dict):
        clock = {}
        fail("clock_metadata_missing", "run.clock is required")
    if clock.get("width_bits") != 32 or clock.get("counter") != "cp0_count":
        fail("clock_metadata_invalid", "clock must identify the 32-bit CP0 Count counter")
    max_gap = clock.get("max_sample_gap_ticks")
    if not _is_int(max_gap) or not 0 < max_gap <= MAX_UNAMBIGUOUS_DELTA:
        fail("clock_gap_bound_invalid", "max_sample_gap_ticks must be in 1..2^31-1")
        max_gap = MAX_UNAMBIGUOUS_DELTA
    calibration = clock.get("calibration")
    calibrated_hz: float | None = None
    if isinstance(calibration, dict):
        hz = calibration.get("ticks_per_second")
        status = calibration.get("status")
        if isinstance(hz, (int, float)) and not isinstance(hz, bool) and hz > 0:
            calibrated_hz = float(hz)
        if label == "PHYS" and (status != "accepted" or calibrated_hz is None or not _is_sha(calibration.get("sha256"))):
            fail("count_calibration_unbound", "PHYS seconds/rate require an accepted, SHA-pinned Count calibration")
        if status == "accepted" and calibration.get("hardware_profile_id") != hardware_profile.get("profile_id"):
            fail("count_calibration_profile_mismatch", "Count calibration is not bound to the pinned runtime hardware profile")
        if status == "accepted" and not _is_sha(calibration.get("sha256")):
            fail("count_calibration_unbound", "accepted calibration must carry its artifact SHA-256")
    else:
        fail("clock_metadata_missing", "clock.calibration must explicitly be accepted, synthetic, or unavailable")

    limits = run.get("limits")
    if not isinstance(limits, dict):
        limits = {}
        fail("run_limits_missing", "run.limits is required")
    min_tokens = limits.get("minimum_text_tokens")
    max_wall_seconds = limits.get("max_wall_seconds")
    max_stall_seconds = limits.get("max_output_stall_seconds")
    min_evictions = limits.get("minimum_context_evictions")
    for name, value in (("minimum_text_tokens", min_tokens), ("max_wall_seconds", max_wall_seconds), ("max_output_stall_seconds", max_stall_seconds), ("minimum_context_evictions", min_evictions)):
        if not _is_int(value) or value <= 0:
            fail("run_limits_invalid", f"limits.{name} must be a positive integer")
    if label == "PHYS" and synthetic is False and min_tokens != 512:
        fail("run_limits_invalid", "physical acceptance minimum_text_tokens must be 512")
    if isinstance(max_wall_seconds, int) and max_wall_seconds > 1800:
        fail("run_limits_invalid", "wall timeout must be bounded to 1800 seconds or less")
    if isinstance(min_evictions, int) and min_evictions < 2:
        fail("run_limits_invalid", "physical sustained run must require at least two context evictions")

    events = receipt.get("events")
    if not isinstance(events, list) or not events:
        events = []
        fail("events_missing", "events must be a non-empty ordered array")

    event_ids: set[str] = set()
    seen_types: dict[str, list[dict[str, Any]]] = {}
    unwrapped: list[int] = []
    totals_by_event_id: dict[str, int] = {}
    wraps = 0
    previous_count: int | None = None
    previous_total = 0
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            fail("event_invalid", f"event at array position {index} is not an object")
            continue
        if event.get("seq") != index:
            fail("event_sequence", f"event at position {index} has non-contiguous seq {event.get('seq')!r}")
        event_id = event.get("event_id")
        if not isinstance(event_id, str) or not event_id:
            fail("event_id_invalid", f"event {index} has no event_id")
        elif event_id in event_ids:
            fail("duplicate_event_id", f"event_id {event_id!r} occurs more than once")
        else:
            event_ids.add(event_id)
        if event.get("run_id") != run_id:
            fail("event_run_mismatch", f"event {index} does not belong to run_id")
        kind = event.get("type")
        if not isinstance(kind, str) or not kind:
            fail("event_type_invalid", f"event {index} has no type")
            kind = "invalid"
        seen_types.setdefault(kind, []).append(event)
        count = event.get("count32")
        if not _is_int(count) or not 0 <= count < MOD32:
            fail("counter_value_invalid", f"event {index} count32 must be an unsigned 32-bit integer")
            continue
        if previous_count is None:
            total = 0
        else:
            delta = (count - previous_count) & 0xFFFFFFFF
            if delta > max_gap:
                fail("counter_interval_ambiguous", f"event {index} delta {delta} exceeds max_sample_gap_ticks {max_gap}")
            if count < previous_count:
                wraps += 1
            total = previous_total + delta
        unwrapped.append(total)
        if isinstance(event_id, str):
            totals_by_event_id[event_id] = total
        previous_count = count
        previous_total = total

    if not events or not isinstance(events[0], dict) or events[0].get("type") != "prompt_ingested":
        fail("prompt_ingest_event", "the first event must be prompt_ingested")
    if len(seen_types.get("prompt_ingested", [])) != 1:
        fail("prompt_ingest_event", "exactly one prompt_ingested event is required")
    elif seen_types["prompt_ingested"][0].get("prompt_id") != prompt.get("prompt_id"):
        fail("prompt_ingest_event", "prompt_ingested event does not match the pinned prompt_id")
    if len(seen_types.get("decode_started", [])) != 1:
        fail("decode_start_event", "exactly one decode_started event is required")
    finish_events = seen_types.get("run_finished", [])
    if len(finish_events) != 1:
        fail("run_finish_event", "exactly one run_finished event is required")
    if "teardown" in seen_types:
        fail("teardown_event", "host teardown metadata belongs outside the guest CP0 event timeline")
    if finish_events and events and (not isinstance(events[-1], dict) or events[-1].get("type") != "run_finished"):
        fail("run_finish_event", "run_finished must be the final guest-timed event")
    teardown = receipt.get("teardown")
    if not isinstance(teardown, dict):
        teardown = None
        fail("teardown_event", "separate host teardown metadata is required")
    if len(seen_types.get("memory_sample", [])) < 2:
        fail("memory_samples_missing", "startup and teardown memory/guard samples are required")

    output_events = seen_types.get("token_committed", [])
    proposal_status: dict[str, str] = {}
    for event in seen_types.get("draft_proposed", []):
        pid = event.get("proposal_id")
        if not isinstance(pid, str) or not pid or pid in proposal_status:
            fail("proposal_id_invalid", "draft proposal IDs must be unique non-empty strings")
        else:
            proposal_status[pid] = "pending"
    for event in seen_types.get("proposal_rejected", []):
        pid = event.get("proposal_id")
        if pid not in proposal_status:
            fail("proposal_resolution", f"rejection refers to unknown proposal {pid!r}")
        elif proposal_status[pid] != "pending":
            fail("proposal_resolution", f"proposal {pid!r} is resolved more than once")
        else:
            proposal_status[pid] = "rejected"

    commits_by_index: dict[int, dict[str, Any]] = {}
    text_bytes_by_index: dict[int, bytes] = {}
    expected_index = 1
    committed_text_bytes = bytearray()
    for event in output_events:
        out_index = event.get("output_index")
        if not _is_int(out_index) or out_index <= 0:
            fail("output_index_invalid", "committed outputs require positive integer output_index")
            continue
        if out_index in commits_by_index:
            fail("duplicate_output", f"output_index {out_index} was committed more than once")
        if out_index != expected_index:
            fail("missing_output", f"expected output_index {expected_index}, observed {out_index}")
        expected_index = out_index + 1
        commits_by_index[out_index] = event
        token_class = event.get("token_class")
        if token_class not in {"text", "eos", "bos", "padding", "synthetic_benchmark_position", "control"}:
            fail("token_class_invalid", f"output {out_index} has an unknown token_class")
        text_piece = b""
        if token_class == "text":
            piece_hex = event.get("text_piece_hex")
            if not isinstance(piece_hex, str) or HEX_RE.fullmatch(piece_hex) is None or len(piece_hex) == 0:
                fail("text_piece_invalid", f"text output {out_index} requires non-empty even-length UTF-8 bytes in hex")
            else:
                text_piece = bytes.fromhex(piece_hex)
                committed_text_bytes.extend(text_piece)
                text_bytes_by_index[out_index] = text_piece
        elif "text_piece_hex" in event:
            fail("excluded_token_has_text", f"non-text output {out_index} must not contribute generated text bytes")
        pid = event.get("proposal_id")
        if pid is not None:
            if pid not in proposal_status:
                fail("proposal_resolution", f"commit refers to unknown proposal {pid!r}")
            elif proposal_status[pid] != "pending":
                fail("rejected_proposal_committed", f"proposal {pid!r} was rejected or already committed")
            else:
                proposal_status[pid] = "committed"
    for pid, status in proposal_status.items():
        if status == "pending":
            fail("proposal_unresolved", f"proposal {pid!r} has no commit or rejection event")

    expected_policy_id = None
    if isinstance(pins.get("n4_policy"), dict):
        expected_policy_id = pins["n4_policy"].get("policy_id")
    eviction_positions: list[int] = []
    for event in seen_types.get("context_eviction", []):
        policy_id = event.get("policy_id")
        if policy_id != expected_policy_id:
            fail("eviction_policy_mismatch", "context eviction policy_id differs from the pinned N4 policy")
        absolute_position = event.get("absolute_position")
        window_start = event.get("window_start_position")
        evicted_through = event.get("evicted_through_position")
        if not all(_is_int(x) and x >= 0 for x in (absolute_position, window_start, evicted_through)):
            fail("eviction_event_invalid", "eviction positions must be non-negative integers")
        else:
            if window_start > absolute_position or evicted_through >= window_start:
                fail("eviction_event_invalid", "eviction positions do not describe a completed finite-context rollover")
            if eviction_positions and absolute_position <= eviction_positions[-1]:
                fail("eviction_event_order", "absolute context positions must increase across evictions")
            eviction_positions.append(absolute_position)
        if not _is_sha(event.get("state_digest_sha256")):
            fail("eviction_state_digest", "each eviction must carry a pinned-state digest")
    if isinstance(min_evictions, int) and len(eviction_positions) < min_evictions:
        fail("context_turnover_missing", f"observed {len(eviction_positions)} evictions; required at least {min_evictions}")

    max_live = 0
    prior_high = 0
    memory_events = seen_types.get("memory_sample", [])
    for event in memory_events:
        live = event.get("rdram_live_bytes")
        high = event.get("rdram_high_water_bytes")
        guards = event.get("guard_status")
        if not _is_int(live) or live < 0 or not _is_int(high) or high < live:
            fail("memory_sample_invalid", "memory sample needs valid live/high-water byte values")
            continue
        if high < prior_high:
            fail("memory_high_water_regressed", "RDRAM high-water value must be monotonic")
        prior_high = max(prior_high, high)
        max_live = max(max_live, high)
        if guards != "pass":
            fail("guard_failure", "every retained memory sample must report passing guards")

    error_events = seen_types.get("error", [])
    guest_errors: list[dict[str, Any]] = []
    for event in error_events:
        guest_errors.append({"code": event.get("code"), "severity": event.get("severity"), "detail": event.get("detail")})
        if event.get("severity") == "error":
            fail("guest_error", f"guest error event {event.get('code')!r} is present")
        elif event.get("severity") not in {"warning", "info"}:
            fail("error_severity_invalid", "error severity must be error, warning, or info")

    render_events = seen_types.get("render", [])
    render_by_id: dict[str, dict[str, Any]] = {}
    for event in render_events:
        through = event.get("through_output_index")
        digest = event.get("transcript_sha256")
        if not _is_int(through) or through < 0 or through > len(commits_by_index):
            fail("render_range_invalid", "render through_output_index must reference committed output")
            continue
        if not _is_sha(digest):
            fail("render_digest_invalid", "render requires transcript_sha256")
        else:
            data = b"".join(text_bytes_by_index.get(i, b"") for i in range(1, through + 1))
            if _sha(data) != digest:
                fail("render_digest_mismatch", f"render event {event.get('event_id')!r} transcript digest differs from committed text")
        render_by_id[event.get("event_id")] = event

    last_frame: int | None = None
    visible_high = 0
    vi_events = seen_types.get("vi_present", [])
    visible_event_indices: list[int] = []
    for event in vi_events:
        render_id = event.get("render_event_id")
        render = render_by_id.get(render_id)
        if render is None:
            fail("vi_render_reference", f"VI event refers to missing render {render_id!r}")
        frame = event.get("frame32")
        if not _is_int(frame) or not 0 <= frame < MOD32:
            fail("vi_frame_invalid", "VI frame32 must be unsigned 32-bit")
        elif last_frame is not None:
            frame_delta = (frame - last_frame) & 0xFFFFFFFF
            if frame_delta == 0 or frame_delta > 0x7FFFFFFF:
                fail("vi_frame_order", "VI frame counter must advance by a wrap-safe positive delta")
        if _is_int(frame):
            last_frame = frame
        visible = event.get("visible_through_output_index")
        render_through = render.get("through_output_index", -1) if render else -1
        if not _is_int(visible) or visible < visible_high or visible > render_through:
            fail("vi_visibility_order", "VI visibility must advance monotonically within its referenced render")
        else:
            visible_high = visible
            visible_event_indices.append(visible)

    text_output_count = sum(1 for e in output_events if e.get("token_class") == "text")
    visible_text_count = sum(
        1 for index, event in commits_by_index.items()
        if index <= visible_high and event.get("token_class") == "text"
    )
    text_bytes = len(committed_text_bytes)
    try:
        bytes(committed_text_bytes).decode("utf-8")
    except UnicodeDecodeError:
        fail("transcript_utf8_invalid", "committed text pieces do not form valid UTF-8")
    display_enabled = display_mode == "on"
    if display_enabled:
        if not vi_events or not render_events:
            fail("vi_activity_missing", "display-on arms require render and VI-present events")
        if output_events and visible_high < max(commits_by_index, default=0):
            fail("output_not_fully_visible", "final VI high-water must cover every committed output event")
        if visible_text_count != text_output_count:
            fail("output_not_fully_visible", "not every committed text token was observed on a VI-present frame")
    elif vi_events or render_events:
        fail("display_off_has_vi_activity", "display-off control arms must not render or issue VI-present events")

    finish: dict[str, Any] | None = finish_events[0] if len(finish_events) == 1 else None
    termination = finish.get("termination_reason") if finish else None
    if termination not in {"completed", "wall_timeout", "output_stall", "error"}:
        fail("termination_reason_invalid", "run_finished must identify completed, wall_timeout, output_stall, or error")
    if finish is not None:
        if finish.get("committed_output_count") != len(output_events):
            fail("finish_count_mismatch", "run_finished committed_output_count differs from event stream")
        if finish.get("visible_text_count") != visible_text_count:
            fail("finish_count_mismatch", "run_finished visible_text_count differs from VI-confirmed events")
        if termination != "completed":
            fail("run_terminated_early", f"run ended with {termination}")

    if teardown is not None:
        park_pin = pins.get("park_rom", {}).get("sha256") if isinstance(pins.get("park_rom"), dict) else None
        rom_pin = pins.get("rom", {}).get("sha256") if isinstance(pins.get("rom"), dict) else None
        if teardown.get("candidate_rom_readback_sha256") != rom_pin:
            fail("candidate_rom_readback", "candidate ROM readback differs from pinned ROM")
        if teardown.get("restored_park_rom_sha256") != park_pin or teardown.get("post_run_rom_readback_sha256") != park_pin:
            fail("restore_rom_readback", "park ROM restoration/readback differs from pinned park ROM")
        if teardown.get("restore_status") != "pass" or teardown.get("integrity_status") != "pass":
            fail("restore_or_integrity_failure", "teardown integrity and restoration must both pass")
        if teardown.get("sc64_lock_released") is not True:
            fail("lock_release_missing", "teardown must confirm SC64 lock released")

    # Map each event to its accumulated wide total.  Invalid count rows already
    # produce parser errors; retaining a partial timing summary remains useful.
    def event_total(event: dict[str, Any] | None) -> int | None:
        if not event:
            return None
        return totals_by_event_id.get(event.get("event_id"))

    prompt_event = seen_types.get("prompt_ingested", [None])[0]
    decode_event = seen_types.get("decode_started", [None])[0]
    final_visible_event = vi_events[-1] if vi_events else None
    text_commit_events = [e for e in output_events if e.get("token_class") == "text"]
    final_text_commit_event = text_commit_events[-1] if text_commit_events else None
    prompt_total = event_total(prompt_event)
    decode_total = event_total(decode_event)
    final_visible_total = event_total(final_visible_event)
    final_commit_total = event_total(final_text_commit_event)
    output_end_total = final_visible_total if display_enabled else final_commit_total
    if output_end_total is None and finish is not None:
        output_end_total = event_total(finish)
    prompt_ticks = output_end_total - prompt_total if output_end_total is not None and prompt_total is not None else None
    generation_ticks = final_commit_total - decode_total if final_commit_total is not None and decode_total is not None else None
    visible_generation_ticks = final_visible_total - decode_total if final_visible_total is not None and decode_total is not None else None
    finish_total = event_total(finish) if finish else None
    receipt_end_total = finish_total
    cumulative_ticks = receipt_end_total - prompt_total if receipt_end_total is not None and prompt_total is not None else None
    prompt_seconds = prompt_ticks / calibrated_hz if prompt_ticks is not None and calibrated_hz else None
    generation_seconds = generation_ticks / calibrated_hz if generation_ticks is not None and calibrated_hz else None
    visible_generation_seconds = visible_generation_ticks / calibrated_hz if visible_generation_ticks is not None and calibrated_hz else None
    generation_rate = text_output_count / generation_seconds if generation_seconds and generation_seconds > 0 else None
    visible_generation_rate = visible_text_count / visible_generation_seconds if visible_generation_seconds and visible_generation_seconds > 0 else None
    measured_count = visible_text_count if display_enabled else text_output_count
    full_rate = measured_count / prompt_seconds if prompt_seconds and prompt_seconds > 0 else None

    if calibrated_hz is not None and isinstance(max_stall_seconds, int) and decode_total is not None:
        latest_text_total = decode_total
        decode_pos = next((i for i, e in enumerate(events) if isinstance(e, dict) and e.get("type") == "decode_started"), -1)
        finish_pos = next((i for i, e in enumerate(events) if isinstance(e, dict) and e.get("type") == "run_finished"), len(events))
        stall_reported = False
        for event in events[decode_pos + 1:finish_pos + 1] if decode_pos >= 0 else []:
            if not isinstance(event, dict):
                continue
            current_total = totals_by_event_id.get(event.get("event_id"))
            if current_total is None:
                continue
            if event.get("type") == "token_committed" and event.get("token_class") == "text":
                gap_seconds = (current_total - latest_text_total) / calibrated_hz
                if gap_seconds > max_stall_seconds:
                    fail("stalled_output", f"text output gap {gap_seconds:.3f}s exceeds {max_stall_seconds}s")
                    stall_reported = True
                latest_text_total = current_total
            elif (current_total - latest_text_total) / calibrated_hz > max_stall_seconds and not stall_reported:
                fail("stalled_output", f"no committed text output for more than {max_stall_seconds}s")
                stall_reported = True

    if calibrated_hz is not None and isinstance(max_wall_seconds, int) and prompt_seconds is not None and prompt_seconds > max_wall_seconds:
        fail("wall_timeout_exceeded", f"prompt-to-output duration {prompt_seconds:.3f}s exceeds {max_wall_seconds}s")
    if isinstance(min_tokens, int) and measured_count < min_tokens:
        fail("minimum_output_not_met", f"measured committed text tokens {measured_count} < required {min_tokens}")
    if label == "PHYS" and synthetic is False and run.get("arm") == "sparse_display_on" and visible_generation_rate is not None and visible_generation_rate < 1.0:
        fail("sustained_rate_below_target", f"sparse display-on visible rate {visible_generation_rate:.6f} tokens/s < 1.0")

    accepted = not failures
    if accepted and synthetic:
        classification = "PASS_SYNTHETIC_HARNESS_ONLY"
    elif accepted and label == "PHYS":
        classification = "PASS_PHYS_VISIBLE_ACCEPTANCE" if run.get("arm") == "sparse_display_on" else "PASS_PHYS_CONTROL_ONLY"
    elif accepted:
        classification = f"PASS_{label}_RECEIPT_ONLY"
    else:
        classification = "FAIL"

    context_trace = [
        {
            "policy_id": e.get("policy_id"),
            "absolute_position": e.get("absolute_position"),
            "window_start_position": e.get("window_start_position"),
            "evicted_through_position": e.get("evicted_through_position"),
            "state_digest_sha256": e.get("state_digest_sha256"),
        }
        for e in seen_types.get("context_eviction", [])
    ]
    return {
        "schema": "n8-visible-generation-summary/v1",
        "run_id": run_id,
        "arm": run.get("arm"),
        "evidence_label": label,
        "synthetic": synthetic,
        "accepted": accepted,
        "classification": classification,
        "failure_codes": sorted({f["code"] for f in failures}),
        "failures": failures,
        "guest_errors": guest_errors,
        "counts": {
            "committed_output_events": len(output_events),
            "committed_text_tokens": text_output_count,
            "vi_visible_text_tokens": visible_text_count,
            "text_utf8_bytes": text_bytes,
            "rejected_draft_proposals": sum(1 for x in proposal_status.values() if x == "rejected"),
            "context_evictions": len(eviction_positions),
            "count32_wraps": wraps,
            "rdram_high_water_bytes": max_live,
        },
        "duration": {
            "cumulative_receipt_ticks_raw": cumulative_ticks,
            "generation_ticks_raw": generation_ticks,
            "generation_visible_ticks_raw": visible_generation_ticks,
            "prompt_to_final_output_ticks_raw": prompt_ticks,
            "ticks_per_second": calibrated_hz,
            "generation_seconds": generation_seconds,
            "generation_visible_seconds": visible_generation_seconds,
            "prompt_to_final_output_seconds": prompt_seconds,
            "committed_generation_text_tokens_per_second": generation_rate,
            "vi_visible_generation_text_tokens_per_second": visible_generation_rate,
            "full_prompt_to_output_text_tokens_per_second": full_rate,
            "calibration_status": calibration.get("status") if isinstance(calibration, dict) else None,
            "seconds_basis": (
                "accepted_profile_bound_calibration" if isinstance(calibration, dict) and calibration.get("status") == "accepted"
                else ("nominal_unverified" if isinstance(calibration, dict) and calibration.get("status") == "nominal_unverified" else "synthetic_fixture" if isinstance(calibration, dict) and calibration.get("status") == "synthetic_fixture" else "raw_ticks_only")
            ),
        },
        "pairing": {
            "pair_id": run.get("pair_id"),
            "telemetry_mode": telemetry_mode,
            "display_mode": display_mode,
            "text_transcript_sha256": _sha(bytes(committed_text_bytes)),
            "token_stream_sha256": _sha("\n".join(
                f"{e.get('output_index')}:{e.get('token_class')}:{e.get('token_id')}"
                for e in output_events
            ).encode("ascii")),
            "context_trace_sha256": _sha(json.dumps(context_trace, sort_keys=True, separators=(",", ":")).encode("utf-8")),
        },
        "what_this_does_not_show": [
            "A synthetic parser pass proves only this harness's event validation and counter arithmetic.",
            "A PHYS receipt alone does not prove language quality; the same export must pass the pinned active quality screen.",
            "No result is clean-data evidence; UNCLEAN residuals remain attached.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("receipt", type=Path)
    parser.add_argument("--expected-run-id", required=True)
    parser.add_argument("--expected-run-nonce", required=True)
    parser.add_argument("--summary", type=Path, help="write an additional JSON summary")
    args = parser.parse_args(argv)
    try:
        receipt = json.loads(args.receipt.read_text(encoding="utf-8"))
    except Exception as exc:
        print(json.dumps({"accepted": False, "classification": "FAIL", "failure_codes": ["receipt_read_error"], "detail": str(exc)}, indent=2))
        return 2
    result = validate_receipt(receipt, expected_run_id=args.expected_run_id, expected_run_nonce=args.expected_run_nonce)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    print(rendered)
    if args.summary:
        args.summary.write_text(rendered + "\n", encoding="utf-8")
    return 0 if result["accepted"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
