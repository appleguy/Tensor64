#!/usr/bin/env python3
"""Synthetic adversarial event-stream tests for the N8 offline receipt parser."""
from __future__ import annotations

import copy
import hashlib
import json
import unittest
from pathlib import Path

from n8_receipt import MOD32, SCHEMA, validate_receipt
from compare_arms import compare_manifest

ROOT = Path(__file__).resolve().parent
FIXTURES = ROOT / "fixtures"
RUN_ID = "n8-synthetic-run-001"
RUN_NONCE = "0123456789abcdef0123456789abcdef"


def sha(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def make_event(receipt: dict, kind: str, count: int, **fields: object) -> dict:
    index = len(receipt["events"])
    event = {
        "seq": index,
        "event_id": f"e{index:03d}",
        "run_id": receipt["run"]["run_id"],
        "type": kind,
        "count32": count & 0xFFFFFFFF,
    }
    event.update(fields)
    receipt["events"].append(event)
    return event


def base_receipt() -> dict:
    start = 0xF0000000
    receipt = {
        "schema": SCHEMA,
        "receipt_created_utc": "2026-10-29T10:02:00Z",
        "evidence": {
            "label": "HOST",
            "cleanliness": "UNCLEAN",
            "residuals": ["synthetic fixture only", "no integrated ROM or console run"],
            "synthetic": True,
            "claim_scope": "parser fixture only",
        },
        "run": {
            "run_id": RUN_ID,
            "run_nonce": RUN_NONCE,
            "arm": "synthetic_fixture",
            "pair_id": "fixture-pair",
            "configuration": {"telemetry_mode": "sparse", "display_mode": "on", "rng_seed": 7},
            "started_utc": "2026-10-29T10:00:00Z",
            "clock": {
                "counter": "cp0_count",
                "width_bits": 32,
                "max_sample_gap_ticks": 0x10000000,
                "calibration": {
                    "status": "synthetic_fixture",
                    "artifact_id": "fixture-clock",
                    "sha256": None,
                    "hardware_profile_id": "synthetic-only",
                    "ticks_per_second": 100000000,
                    "lower_bound": None,
                    "upper_bound": None,
                },
            },
            "limits": {
                "minimum_text_tokens": 2,
                "max_wall_seconds": 100,
                "max_output_stall_seconds": 1,
                "minimum_context_evictions": 2,
                "sparse_telemetry_interval_tokens": 16,
                "dense_telemetry_interval_tokens": 1,
            },
        },
        "pins": {
            "rom": {"sha256": "1" * 64, "build_id": "fixture-rom"},
            "elf": {"sha256": "2" * 64},
            "model": {"sha256": "3" * 64, "artifact_id": "fixture-model"},
            "tokenizer": {"sha256": "4" * 64, "artifact_id": "fixture-tokenizer"},
            "runtime_source": {"commit": "a" * 40},
            "hardware_profile": {"profile_id": "synthetic-only", "sha256": "d" * 64},
            "n2_schedule": {"issue": "SCO-174", "schedule_id": "fixture-schedule", "sha256": "5" * 64},
            "n4_policy": {"issue": "SCO-176", "policy_id": "fixture-window-v1", "sha256": "6" * 64},
            "quality_export": {"export_id": "fixture-export", "sha256": "7" * 64, "model_sha256": "3" * 64, "tokenizer_sha256": "4" * 64},
            "quality_screen": {"screen_id": "fixture-screen", "sha256": "8" * 64, "tested_export_id": "fixture-export", "status": "pass"},
            "prompt_set": {"sha256": "9" * 64, "artifact_id": "public-fixture-prompts"},
            "park_rom": {"sha256": "0" * 64, "artifact_id": "fixture-stock-park"},
        },
        "prompt": {
            "prompt_id": "public-fixture-prompt-1",
            "role": "public",
            "sha256": sha(b"Synthetic prompt; not a model evaluation."),
            "utf8_bytes": len(b"Synthetic prompt; not a model evaluation."),
        },
        "events": [],
        "teardown": {
            "completed_utc": "2026-10-29T10:02:00Z",
            "candidate_rom_readback_sha256": "1" * 64,
            "restored_park_rom_sha256": "0" * 64,
            "post_run_rom_readback_sha256": "0" * 64,
            "restore_status": "pass",
            "integrity_status": "pass",
            "sc64_lock_released": True,
        },
    }
    make_event(receipt, "prompt_ingested", start, prompt_id=receipt["prompt"]["prompt_id"])
    make_event(receipt, "memory_sample", start + 1, rdram_live_bytes=1000000, rdram_high_water_bytes=1200000, guard_status="pass")

    # Thirty-two short samples span two complete uint32 wraps.  Each delta is
    # deliberately less than half range, so summing these deltas is unambiguous.
    counter = start
    for i in range(32):
        counter = (counter + 0x10000000) & 0xFFFFFFFF
        make_event(receipt, "clock_checkpoint", counter, checkpoint_index=i + 1)
        if i == 7:
            make_event(receipt, "context_eviction", counter, policy_id="fixture-window-v1", absolute_position=257, window_start_position=2, evicted_through_position=1, state_digest_sha256="b" * 64)
        if i == 23:
            make_event(receipt, "context_eviction", counter, policy_id="fixture-window-v1", absolute_position=513, window_start_position=258, evicted_through_position=257, state_digest_sha256="c" * 64)

    make_event(receipt, "decode_started", counter)
    make_event(receipt, "draft_proposed", counter + 1000, proposal_id="draft-rejected", token_id=500)
    make_event(receipt, "proposal_rejected", counter + 1100, proposal_id="draft-rejected", reject_reason="target_mismatch")
    make_event(receipt, "token_committed", counter + 1200, output_index=1, token_class="bos", token_id=1)
    make_event(receipt, "token_committed", counter + 1300, output_index=2, token_class="text", token_id=42, text_piece_hex="41")
    make_event(receipt, "draft_proposed", counter + 1400, proposal_id="draft-accepted", token_id=43)
    make_event(receipt, "token_committed", counter + 1500, output_index=3, token_class="text", token_id=43, text_piece_hex="c3a9", proposal_id="draft-accepted")
    rendered = make_event(receipt, "render", counter + 1600, through_output_index=3, transcript_sha256=sha(b"A\xc3\xa9"))
    make_event(receipt, "vi_present", counter + 1700, render_event_id=rendered["event_id"], frame32=0xFFFFFFFF, visible_through_output_index=2)
    make_event(receipt, "vi_present", counter + 1800, render_event_id=rendered["event_id"], frame32=0, visible_through_output_index=3)
    make_event(receipt, "memory_sample", counter + 1900, rdram_live_bytes=1100000, rdram_high_water_bytes=1400000, guard_status="pass")
    make_event(receipt, "run_finished", counter + 2000, termination_reason="completed", committed_output_count=3, visible_text_count=2)
    return receipt


def resequence(receipt: dict) -> None:
    for index, event in enumerate(receipt["events"]):
        event["seq"] = index
        event["event_id"] = f"e{index:03d}"
        if event["type"] == "vi_present":
            # render references are rebound after all IDs are reassigned below.
            pass
    renders = [e for e in receipt["events"] if e["type"] == "render"]
    for event in receipt["events"]:
        if event["type"] == "vi_present" and renders:
            event["render_event_id"] = renders[-1]["event_id"]


def build_fixtures() -> dict[str, dict]:
    valid = base_receipt()
    fixtures = {"valid_wrap_and_reject.json": copy.deepcopy(valid)}

    duplicate = copy.deepcopy(valid)
    commit = next(e for e in duplicate["events"] if e["type"] == "token_committed" and e["output_index"] == 3)
    duplicate_event = copy.deepcopy(commit)
    duplicate_event["event_id"] = "duplicate-output-event"
    duplicate_event["count32"] = (duplicate_event["count32"] + 50) & 0xFFFFFFFF
    duplicate["events"].insert(duplicate["events"].index(commit) + 1, duplicate_event)
    resequence(duplicate)
    fixtures["duplicate_output.json"] = duplicate

    missing = copy.deepcopy(valid)
    last_commit = next(e for e in missing["events"] if e["type"] == "token_committed" and e["output_index"] == 3)
    last_commit["output_index"] = 4
    for event in missing["events"]:
        if event["type"] in {"render", "vi_present"}:
            event["through_output_index"] = 4 if event["type"] == "render" else event.get("visible_through_output_index")
            if event["type"] == "vi_present" and event.get("visible_through_output_index") == 3:
                event["visible_through_output_index"] = 4
    missing["events"][-3]["committed_output_count"] = 3
    resequence(missing)
    fixtures["missing_output.json"] = missing

    stale = copy.deepcopy(valid)
    stale["run"]["run_id"] = "previous-run"
    for event in stale["events"]:
        event["run_id"] = "previous-run"
    fixtures["stale_receipt.json"] = stale

    stalled = copy.deepcopy(valid)
    events = stalled["events"]
    decode_index = next(i for i, e in enumerate(events) if e["type"] == "decode_started")
    base_count = events[decode_index]["count32"]
    checkpoint = copy.deepcopy(events[decode_index])
    checkpoint.update({"type": "clock_checkpoint", "checkpoint_index": 99, "count32": (base_count + 150000000) & 0xFFFFFFFF, "event_id": "stall-checkpoint"})
    events.insert(decode_index + 1, checkpoint)
    # Shift all later events by the inserted 1.5 s gap to keep their own short
    # counter deltas intact and make the no-output interval explicit.
    for event in events[decode_index + 2:]:
        event["count32"] = (event["count32"] + 150000000) & 0xFFFFFFFF
    resequence(stalled)
    fixtures["stalled_output.json"] = stalled

    guest_error = copy.deepcopy(valid)
    finish_event = next(e for e in guest_error["events"] if e["type"] == "run_finished")
    guest_error["events"].insert(guest_error["events"].index(finish_event), {
        "seq": -1, "event_id": "guest-error", "run_id": RUN_ID, "type": "error",
        "count32": (finish_event["count32"] - 10) & 0xFFFFFFFF,
        "severity": "error", "code": "synthetic_guard_trip", "detail": "fixture failure is preserved",
    })
    resequence(guest_error)
    fixtures["guest_error.json"] = guest_error

    restore_failure = copy.deepcopy(valid)
    teardown = restore_failure["teardown"]
    teardown["restore_status"] = "fail"
    teardown["integrity_status"] = "fail"
    teardown["post_run_rom_readback_sha256"] = "f" * 64
    resequence(restore_failure)
    fixtures["restore_failure.json"] = restore_failure

    return fixtures


def build_pair_fixtures() -> tuple[dict[str, dict], dict]:
    pair_id = "n8-paired-fixture"
    receipts: dict[str, dict] = {}
    arms: dict[str, dict[str, str]] = {}
    for index, (arm, telemetry, display) in enumerate((
        ("sparse_display_on", "sparse", "on"),
        ("dense_display_on", "dense", "on"),
        ("sparse_display_off", "sparse", "off"),
        ("dense_display_off", "dense", "off"),
    ), start=1):
        receipt = base_receipt()
        run_id = f"n8-paired-{arm}"
        nonce = f"{index:032x}"
        receipt["run"]["run_id"] = run_id
        receipt["run"]["run_nonce"] = nonce
        receipt["run"]["arm"] = arm
        receipt["run"]["pair_id"] = pair_id
        receipt["run"]["configuration"] = {"telemetry_mode": telemetry, "display_mode": display, "rng_seed": 7}
        for event in receipt["events"]:
            event["run_id"] = run_id
        if display == "off":
            receipt["events"] = [e for e in receipt["events"] if e["type"] not in {"render", "vi_present"}]
            finish = next(e for e in receipt["events"] if e["type"] == "run_finished")
            finish["visible_text_count"] = 0
        resequence(receipt)
        receipts[arm] = receipt
        arms[arm] = {"receipt": f"paired_{arm}.json", "expected_run_id": run_id, "expected_run_nonce": nonce}
    manifest = {"schema": "n8-visible-generation-pair/v1", "pair_id": pair_id, "arms": arms}
    return receipts, manifest


def write_fixtures() -> None:
    FIXTURES.mkdir(parents=True, exist_ok=True)
    for name, receipt in build_fixtures().items():
        (FIXTURES / name).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    pair_receipts, pair_manifest = build_pair_fixtures()
    for arm, receipt in pair_receipts.items():
        (FIXTURES / f"paired_{arm}.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (FIXTURES / "paired_manifest.json").write_text(json.dumps(pair_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class ReceiptFixtureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (FIXTURES / "valid_wrap_and_reject.json").exists():
            write_fixtures()

    def load(self, name: str) -> dict:
        return json.loads((FIXTURES / name).read_text(encoding="utf-8"))

    def test_valid_multwrap_and_rejected_draft_are_counted_correctly(self) -> None:
        result = validate_receipt(self.load("valid_wrap_and_reject.json"), expected_run_id=RUN_ID, expected_run_nonce=RUN_NONCE)
        self.assertTrue(result["accepted"], result["failures"])
        self.assertEqual(result["classification"], "PASS_SYNTHETIC_HARNESS_ONLY")
        self.assertEqual(result["counts"]["count32_wraps"], 2)
        self.assertGreater(result["duration"]["prompt_to_final_output_ticks_raw"], 2 * MOD32)
        self.assertEqual(result["counts"]["rejected_draft_proposals"], 1)
        self.assertEqual(result["counts"]["committed_text_tokens"], 2)
        self.assertEqual(result["counts"]["vi_visible_text_tokens"], 2)
        self.assertEqual(result["counts"]["text_utf8_bytes"], 3)
        self.assertEqual(result["counts"]["context_evictions"], 2)

    def test_duplicate_output_is_retained_as_failure(self) -> None:
        result = validate_receipt(self.load("duplicate_output.json"), expected_run_id=RUN_ID, expected_run_nonce=RUN_NONCE)
        self.assertFalse(result["accepted"])
        self.assertIn("duplicate_output", result["failure_codes"])

    def test_missing_output_is_retained_as_failure(self) -> None:
        result = validate_receipt(self.load("missing_output.json"), expected_run_id=RUN_ID, expected_run_nonce=RUN_NONCE)
        self.assertFalse(result["accepted"])
        self.assertIn("missing_output", result["failure_codes"])

    def test_stale_receipt_nonce_is_rejected(self) -> None:
        result = validate_receipt(self.load("stale_receipt.json"), expected_run_id=RUN_ID, expected_run_nonce=RUN_NONCE)
        self.assertFalse(result["accepted"])
        self.assertIn("stale_run_id", result["failure_codes"])

    def test_stalled_output_is_retained_as_failure(self) -> None:
        result = validate_receipt(self.load("stalled_output.json"), expected_run_id=RUN_ID, expected_run_nonce=RUN_NONCE)
        self.assertFalse(result["accepted"])
        self.assertIn("stalled_output", result["failure_codes"])

    def test_guest_error_is_retained_as_failure(self) -> None:
        result = validate_receipt(self.load("guest_error.json"), expected_run_id=RUN_ID, expected_run_nonce=RUN_NONCE)
        self.assertFalse(result["accepted"])
        self.assertIn("guest_error", result["failure_codes"])
        self.assertEqual(result["guest_errors"][0]["code"], "synthetic_guard_trip")

    def test_restore_failure_is_retained_as_failure(self) -> None:
        result = validate_receipt(self.load("restore_failure.json"), expected_run_id=RUN_ID, expected_run_nonce=RUN_NONCE)
        self.assertFalse(result["accepted"])
        self.assertIn("restore_or_integrity_failure", result["failure_codes"])
        self.assertIn("restore_rom_readback", result["failure_codes"])

    def test_schema_file_is_valid_json(self) -> None:
        schema = json.loads((ROOT / "receipt.schema.json").read_text(encoding="utf-8"))
        self.assertEqual(schema["$schema"], "https://json-schema.org/draft/2020-12/schema")
        self.assertEqual(schema["properties"]["schema"]["const"], SCHEMA)

    def test_four_arm_pair_matches_same_transcript_and_eviction_trace(self) -> None:
        manifest = json.loads((FIXTURES / "paired_manifest.json").read_text(encoding="utf-8"))
        result = compare_manifest(manifest, FIXTURES / "paired_manifest.json")
        self.assertTrue(result["accepted"], result["failures"])
        self.assertEqual(result["classification"], "PASS_SYNTHETIC_PAIRING_ONLY")
        self.assertEqual(result["failure_codes"], [])


if __name__ == "__main__":
    import sys
    if "--write-fixtures" in sys.argv:
        write_fixtures()
        print(f"wrote {len(build_fixtures())} adversarial receipts, 4 paired-arm receipts, and 1 pair manifest under {FIXTURES}")
    else:
        unittest.main()
