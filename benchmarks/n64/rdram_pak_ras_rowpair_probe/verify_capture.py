#!/usr/bin/env python3
"""Strict offline verifier for a SCO-225 T64RAS Pak row-pair capture."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
import zlib
from pathlib import Path

from probe_contract import (
    BOOT_RAW, CANDIDATE_RAW, COUNT_HZ, MODE_CURRENT_MASK, RI_REFRESH_DYNAMIC_MASK, PHASES, READBACK_STABLE,
    RDRAM_CHIPS, RDRAM_FIELDS, RDRAM_IDS, bswap32, expected_digest, load_json,
    mode_current_changed,
    order_for_rep, phase_penalties,
)
from gen_cases import build_manifest

TOKEN = "T64RAS,"
SCHEMA = "t64_rdram_pak_ras_rowpair_v1"
CASE_SCHEMA = "t64_rdram_pak_ras_rowpair_cases_v1"
RECEIPT_SCHEMA = "t64_rdram_pak_ras_rowpair_build_receipt_v1"
NOT_CHECKSUMMED = {"START", "DONE", "AUX_IDLE"}


class VerifyError(ValueError):
    pass


def _fields(text: str) -> dict[str, str]:
    result: dict[str, str] = {}
    for item in text.split(","):
        if "=" not in item:
            continue
        key, _, value = item.partition("=")
        if key in result:
            raise VerifyError(f"duplicate field {key!r}")
        result[key] = value
    return result


def _int(row: dict[str, str], key: str, base: int = 10) -> int:
    try:
        return int(row[key], base)
    except (KeyError, ValueError) as exc:
        raise VerifyError(f"missing or invalid {key!r}") from exc


def _parse_records(text: str) -> list[tuple[str, dict[str, str], str]]:
    records = []
    for raw in text.splitlines():
        pos = raw.find(TOKEN)
        if pos < 0:
            continue
        line = raw[pos:]
        kind, sep, rest = line[len(TOKEN):].partition(",")
        if not kind:
            raise VerifyError("empty T64RAS record kind")
        records.append((kind, _fields(rest if sep else ""), line + "\n"))
    return records


def _expect(records: list[tuple[str, dict[str, str], str]], index: int,
            kind: str, context: str) -> tuple[dict[str, str], int]:
    if index >= len(records):
        raise VerifyError(f"capture ended before {context}")
    got_kind, fields, _ = records[index]
    if got_kind != kind:
        raise VerifyError(f"{context}: expected {kind}, got {got_kind}")
    return fields, index + 1


def _check_readback(row: dict[str, str], phase: str, boundary: str,
                    boot: dict[str, str] | None) -> None:
    if row.get("phase") != phase or row.get("boundary") != boundary:
        raise VerifyError(f"readback context mismatch at {phase}/{boundary}")
    for key in READBACK_STABLE:
        if not re.fullmatch(r"[0-9a-fA-F]{8}|[0-9]+", row.get(key, "")):
            raise VerifyError(f"missing or malformed readback {key}")
        if boot is not None:
            if key == "ri_refresh":
                if (int(row[key], 16) ^ int(boot[key], 16)) & ~RI_REFRESH_DYNAMIC_MASK:
                    raise VerifyError(f"unmasked RI_REFRESH changed at {phase}/{boundary}")
            elif row[key].lower() != boot[key].lower():
                raise VerifyError(f"stable RI/PI readback changed at {phase}/{boundary}: {key}")
    for key in ("ri_current_load", "ri_werror"):
        if key not in row or not re.fullmatch(r"[0-9a-fA-F]{8}", row[key]):
            raise VerifyError(f"missing or malformed diagnostic readback {key}")


def _check_snapshot(rows: list[tuple[str, dict[str, str], str]], phase: str,
                    boundary: str, boot_rows: list[dict[str, str]] | None,
                    expected_ras: int,
                    dynamic_counts: dict[int, dict[str, int]] | None = None) -> list[dict[str, str]]:
    if len(rows) != 4:
        raise VerifyError(f"expected four RDRAM rows at {phase}/{boundary}")
    current = []
    for i, (kind, row, _) in enumerate(rows):
        if kind != "RDRAM" or row.get("phase") != phase or row.get("boundary") != boundary:
            raise VerifyError(f"unordered RDRAM snapshot at {phase}/{boundary}")
        if (_int(row, "slice") != i or _int(row, "selector") != i * 2 or
                _int(row, "chip") != RDRAM_CHIPS[i] or _int(row, "id") != RDRAM_IDS[i]):
            raise VerifyError(f"unexpected RDRAM device map at {phase}/{boundary}")
        for field in RDRAM_FIELDS:
            if not re.fullmatch(r"[0-9a-fA-F]{8}", row.get(field, "")):
                raise VerifyError(f"missing or malformed RDRAM field {field} at {phase}/{boundary}")
        want = expected_ras if i in (2, 3) else BOOT_RAW
        if int(row["ras_interval"], 16) != want:
            raise VerifyError(f"wrong RAS readback for selector {i * 2} at {phase}/{boundary}")
        if boot_rows is not None:
            old = boot_rows[i]
            for field in RDRAM_FIELDS:
                if field == "ref_row":
                    if int(old[field], 16) != int(row[field], 16):
                        assert dynamic_counts is not None
                        dynamic_counts[RDRAM_CHIPS[i]]["ref_row"] += 1
                    continue
                if field == "ras_interval":
                    continue
                before, after = int(old[field], 16), int(row[field], 16)
                if field == "mode":
                    # Captures keep the raw guest word. Convert only for applying
                    # the register/as-read MODE mask; never rewrite the capture.
                    diff_as_read = bswap32(before ^ after)
                    if mode_current_changed(before, after):
                        assert dynamic_counts is not None
                        dynamic_counts[RDRAM_CHIPS[i]]["mode_cc"] += 1
                    if diff_as_read & ~MODE_CURRENT_MASK:
                        raise VerifyError(f"unexpected MODE change at {phase}/{boundary}")
                elif before != after:
                    raise VerifyError(f"unexpected RDRAM register change at {phase}/{boundary}: {field}")
        current.append(row)
    return current


def _check_bundle(records: list[tuple[str, dict[str, str], str]], index: int,
                  phase: str, boundary: str, boot_readback: dict[str, str],
                  boot_rows: list[dict[str, str]], expected_ras: int,
                  dynamic_counts: dict[int, dict[str, int]]) -> int:
    row, index = _expect(records, index, "PHASE", f"{phase}/{boundary} phase record")
    if row.get("phase") != phase or row.get("boundary") != boundary or _int(row, "expected_ras", 16) != expected_ras:
        raise VerifyError(f"phase marker mismatch at {phase}/{boundary}")
    rb, index = _expect(records, index, "READBACK", f"{phase}/{boundary} state readback")
    _check_readback(rb, phase, boundary, boot_readback)
    rdram_rows = []
    for _ in range(4):
        if index >= len(records):
            raise VerifyError(f"capture ended inside {phase}/{boundary} RDRAM snapshot")
        rdram_rows.append(records[index])
        index += 1
    current = _check_snapshot(rdram_rows, phase, boundary, boot_rows, expected_ras, dynamic_counts)
    state, index = _expect(records, index, "STATE", f"{phase}/{boundary} state verdict")
    for key in ("readbacks_same", "rdram_other_same", "ras_expected", "device_ids_expected",
                "island_canary", "stack_canary", "vi_off", "pass"):
        if state.get(key) != "1":
            raise VerifyError(f"state check {key} failed at {phase}/{boundary}")
    for chip in RDRAM_CHIPS:
        for field in ("ref_row", "mode_cc"):
            key = f"{field}_diff_chip{chip}"
            if _int(state, key) != dynamic_counts[chip][field]:
                raise VerifyError(f"masked-field tripwire counter mismatch at {phase}/{boundary}: {key}")
    if current is None:
        raise VerifyError("internal snapshot validation failure")
    return index


def verify_capture(text: str, case_list: dict, build_receipt: dict,
                   preregistration: dict, rom_bytes: bytes) -> dict:
    if case_list.get("schema") != CASE_SCHEMA:
        raise VerifyError("unsupported case-list schema")
    if build_receipt.get("schema") != RECEIPT_SCHEMA:
        raise VerifyError("unsupported build receipt schema")
    if (build_receipt.get("evidence_class") != "HOST" or build_receipt.get("label") != "UNCLEAN" or
            build_receipt.get("dirty") is not False or
            build_receipt.get("physical_upload_performed") is not False or
            build_receipt.get("physical_measurement_performed") is not False or
            build_receipt.get("independent_review") is not False or
            build_receipt.get("rom_rebuilt_byte_identical") is not True or
            build_receipt.get("rebuilt_rom_sha256") != build_receipt.get("rom_sha256")):
        raise VerifyError("build receipt must remain HOST/UNCLEAN with no physical run or independent review")
    if preregistration.get("schema") != "t64_rdram_pak_ras_rowpair_preregistration_v1":
        raise VerifyError("unsupported preregistration schema")
    mask_policy = preregistration.get("ri_refresh_dynamic_policy_v3", {})
    if (mask_policy.get("allowed_mask_hex") != "0x00010000" or
            mask_policy.get("prediction_and_bands_unchanged") is not True):
        raise VerifyError("frozen RI_REFRESH bit16 mask policy missing or changed")
    case_hash = hashlib.sha256(json.dumps(case_list, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if build_receipt.get("case_list_sha256") != case_hash:
        raise VerifyError("case-list hash differs from build receipt")
    rom_hash = hashlib.sha256(rom_bytes).hexdigest()
    if build_receipt.get("rom_sha256") != rom_hash:
        raise VerifyError("ROM SHA-256 differs from build receipt")
    if b"t64_rdram_pak_ras_rowpair_v1" not in rom_bytes or build_receipt["build_id"].encode() not in rom_bytes:
        raise VerifyError("ROM identity or build ID marker is missing")
    prereg_hash = hashlib.sha256(json.dumps(preregistration, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    if build_receipt.get("preregistration_sha256") != prereg_hash:
        raise VerifyError("preregistration hash differs from build receipt")

    cases = case_list.get("cases")
    if not isinstance(cases, list) or len(cases) != 12:
        raise VerifyError("expected exactly 12 preregistered cases")
    if case_list != build_manifest():
        raise VerifyError("case list differs from the committed generator's frozen protocol")
    by_name = {case.get("name"): case for case in cases}
    if len(by_name) != 12 or any(not isinstance(k, str) for k in by_name):
        raise VerifyError("case names must be unique strings")
    for case in cases:
        if case.get("operations") != 2048 or case.get("bytes") != 8192 or case.get("mode") not in ("load", "store"):
            raise VerifyError(f"invalid case contract for {case.get('name')}")
        for key in ("address", "aux"):
            addr = case.get(key)
            if not isinstance(addr, int) or addr < 0x00400000 or addr >= 0x00800000 or addr % 4:
                raise VerifyError(f"case address {key} is not an aligned Pak address")
    reps = case_list.get("reps")
    if reps != 7 or case_list.get("operations") != 2048:
        raise VerifyError("repetition or operation count differs from preregistration")

    records = _parse_records(text)
    if len(records) < 8 or records[0][0] != "START" or records[1][0] != "META":
        raise VerifyError("capture must start with START and META")
    starts = [r for r in records if r[0] == "START"]
    dones = [i for i, r in enumerate(records) if r[0] == "DONE"]
    if len(starts) != 1 or len(dones) != 1:
        raise VerifyError("expected exactly one START and DONE")
    done_index = dones[0]
    if done_index != len(records) - 2 or records[-1][0] != "AUX_IDLE":
        raise VerifyError("DONE must be followed only by AUX_IDLE")
    if any(r[0] == "ERROR" for r in records[:done_index]):
        raise VerifyError("capture contains an ERROR record")
    start = records[0][1]
    meta = records[1][1]
    if start.get("rom") != "t64_rdram_pak_ras_rowpair_v1" or start.get("build_id") != build_receipt.get("build_id"):
        raise VerifyError("ROM identity or build ID mismatch")
    if meta.get("schema") != SCHEMA or _int(meta, "count_hz") != COUNT_HZ:
        raise VerifyError("capture schema or Count rate mismatch")
    if (_int(meta, "memory_size") != 8 * 1024 * 1024 or _int(meta, "expanded") != 1 or
            _int(meta, "usb_log") != 1 or _int(meta, "reps") != 7 or
            _int(meta, "cases") != 12 or _int(meta, "operations") != 2048 or
            _int(meta, "seed", 0) != case_list["seed"]):
        raise VerifyError("capture META does not match the frozen protocol")
    if meta.get("boot_tuple") != "1/7/10/4" or meta.get("candidate_tuple") != "1/2/2/2":
        raise VerifyError("capture tuple metadata mismatch")
    if start.get("artifact_evidence") != "HOST" or start.get("artifact_cleanliness") != "UNCLEAN":
        raise VerifyError("capture evidence labels do not preserve HOST/UNCLEAN status")
    if _int(meta, "boot_raw", 16) != BOOT_RAW or _int(meta, "candidate_raw", 16) != CANDIDATE_RAW:
        raise VerifyError("encoded RAS tuple mismatch")

    # CRC covers every emit() record, including META, and excludes direct START/DONE/AUX_IDLE lines.
    crc = 0
    line_count = 0
    for kind, _, raw in records[:done_index]:
        if kind not in NOT_CHECKSUMMED:
            crc = zlib.crc32(raw.encode("ascii"), crc)
            line_count += 1
    done = records[done_index][1]
    if done.get("status") != "passed" or _int(done, "phases") != 3 or _int(done, "samples") != 504:
        raise VerifyError("guest did not complete all three phases and 504 samples")
    if _int(done, "lines") != line_count or _int(done, "crc32", 16) != crc:
        raise VerifyError("DONE line count or CRC does not match capture")
    if _int(done, "restore_pass") != 1:
        raise VerifyError("guest did not prove boot tuple restoration")
    dynamic_counts = {
        chip: {"ref_row": 0, "mode_cc": 0} for chip in RDRAM_CHIPS
    }
    if records[-1][1].get("ready") != "1":
        raise VerifyError("AUX_IDLE ready marker missing")

    index = 2
    boot_rb, index = _expect(records, index, "READBACK", "boot state readback")
    _check_readback(boot_rb, "boot", "initial", None)
    boot_rdram_rows = []
    for _ in range(4):
        if index >= len(records):
            raise VerifyError("capture ended in boot RDRAM snapshot")
        boot_rdram_rows.append(records[index])
        index += 1
    boot_rows = _check_snapshot(boot_rdram_rows, "boot", "initial", None, BOOT_RAW)
    all_samples: dict[str, list[dict]] = {phase: [] for phase in PHASES}
    all_orders: dict[str, dict[int, list[str]]] = {phase: {} for phase in PHASES}
    expected_phase_ras = {"stock": BOOT_RAW, "candidate": CANDIDATE_RAW, "restored": BOOT_RAW}
    for phase in PHASES:
        expected_ras = expected_phase_ras[phase]
        index = _check_bundle(records, index, phase, "start", boot_rb, boot_rows,
                              expected_ras, dynamic_counts)
        for rep in range(reps):
            order_record, index = _expect(records, index, "ORDER", f"{phase} repetition {rep} order")
            expected_order = order_for_rep(case_list, rep)
            got_order = order_record.get("names", "").split(":")
            if order_record.get("phase") != phase or _int(order_record, "rep") != rep or got_order != expected_order:
                raise VerifyError(f"case order differs at {phase} repetition {rep}")
            all_orders[phase][rep] = got_order
            for case_name in got_order:
                case = by_name[case_name]
                null_first = case_list["control_first"][str(rep)][case_name]
                expected_roles = ("null", "target") if null_first else ("target", "null")
                for slot, role in enumerate(expected_roles):
                    sample, index = _expect(records, index, "SAMPLE", f"{phase}/{rep}/{case_name}/{role}")
                    for key, value in (("phase", phase), ("case", case_name), ("pair", case["pair"]),
                                       ("role", role), ("mode", case["mode"])):
                        if sample.get(key) != value:
                            raise VerifyError(f"sample {phase}/{rep}/{case_name} has wrong {key}")
                    if _int(sample, "rep") != rep or _int(sample, "order") != slot or _int(sample, "operations") != 2048:
                        raise VerifyError(f"sample repetition/order/count mismatch for {phase}/{rep}/{case_name}")
                    if (_int(sample, "address", 16) != case["address"] or
                            _int(sample, "aux", 16) != case["aux"]):
                        raise VerifyError(f"sample addresses differ from case list for {case_name}")
                    start_count, end_count = _int(sample, "start"), _int(sample, "end")
                    ticks = _int(sample, "ticks")
                    if ((end_count - start_count) & 0xFFFFFFFF) != ticks:
                        raise VerifyError(f"raw Count subtraction mismatch for {phase}/{case_name}")
                    if sample.get("status") != "1":
                        raise VerifyError(f"sample integrity failure for {phase}/{case_name}")
                    if _int(sample, "digest", 16) != expected_digest(case, role):
                        raise VerifyError(f"data digest mismatch for {phase}/{case_name}/{role}")
                    all_samples[phase].append({"phase": phase, "rep": rep, "case": case_name,
                                               "role": role, "ticks": ticks, "digest": sample["digest"]})
            index = _check_bundle(records, index, phase, "rep_end", boot_rb, boot_rows,
                                  expected_ras, dynamic_counts)
        index = _check_bundle(records, index, phase, "end", boot_rb, boot_rows,
                              expected_ras, dynamic_counts)
        if phase == "stock":
            write, index = _expect(records, index, "WRITE", "candidate RAS write")
            if (write.get("phase") != "candidate" or _int(write, "selector") != 4 or
                    write.get("tuple") != "1/2/2/2" or _int(write, "raw", 16) != CANDIDATE_RAW or
                    _int(write, "rb0", 16) != BOOT_RAW or _int(write, "rb2", 16) != BOOT_RAW or
                    _int(write, "rb4", 16) != CANDIDATE_RAW or _int(write, "rb6", 16) != CANDIDATE_RAW or
                    write.get("pass") != "1"):
                raise VerifyError("candidate write/readback proof failed")
        elif phase == "candidate":
            restore, index = _expect(records, index, "RESTORE", "boot tuple restore")
            if (restore.get("attempted") != "1" or restore.get("write_ok") != "1" or
                    restore.get("pass") != "1" or
                    any(_int(restore, f"rb{chip}", 16) != BOOT_RAW for chip in RDRAM_CHIPS)):
                raise VerifyError("boot tuple restoration readback failed")

    if index != done_index:
        raise VerifyError(f"unexpected record before DONE: {records[index][0] if index < done_index else 'extra'}")
    if any(all_orders[p] != all_orders["stock"] for p in PHASES[1:]):
        raise VerifyError("case/repetition order was not held fixed across phases")
    for phase in PHASES:
        if len(all_samples[phase]) != 168:
            raise VerifyError(f"wrong sample count in phase {phase}")
    done = records[done_index][1]
    for chip in RDRAM_CHIPS:
        for field in ("ref_row", "mode_cc"):
            key = f"{field}_diff_chip{chip}"
            if _int(done, key) != dynamic_counts[chip][field]:
                raise VerifyError(f"DONE masked-field tripwire counter mismatch: {key}")

    metrics = {phase: phase_penalties(all_samples[phase], case_list) for phase in PHASES}
    d2 = metrics["candidate"]["mean_ticks_per_load"] - metrics["stock"]["mean_ticks_per_load"]
    d3 = metrics["restored"]["mean_ticks_per_load"] - metrics["stock"]["mean_ticks_per_load"]
    stock_rep = metrics["stock"]["per_repetition"]
    candidate_rep = metrics["candidate"]["per_repetition"]
    geometry_deltas = [candidate_rep[i]["geometry_pair"] - stock_rep[i]["geometry_pair"] for i in range(reps)]
    stock_deltas = [candidate_rep[i]["stock_pair"] - stock_rep[i]["stock_pair"] for i in range(reps)]
    mixed_sign = (statistics.fmean(geometry_deltas) * statistics.fmean(stock_deltas) < 0)
    return {
        "schema": "t64_rdram_pak_ras_rowpair_summary_v1",
        "evidence_class": "UNCLEAN offline verification; not a physical observation without external run provenance",
        "build_id": build_receipt["build_id"],
        "rom_sha256": rom_hash,
        "case_list_sha256": case_hash,
        "preregistration_sha256": prereg_hash,
        "phases": metrics,
        "candidate_change_ticks_per_load": d2,
        "restore_change_ticks_per_load": d3,
        "candidate_band": "mixed/indeterminate" if mixed_sign else ("H-null" if abs(d2) <= 0.5 else "H-effect" if abs(d2) >= 1.0 else "H-coupling"),
        "restore_pass": abs(d3) <= 0.5,
        "masked_field_tripwires": {
            f"chip{chip}": {
                "ref_row_diff_samples": dynamic_counts[chip]["ref_row"],
                "mode_cc_diff_samples": dynamic_counts[chip]["mode_cc"],
            }
            for chip in RDRAM_CHIPS
        },
        "samples": 504,
        "output_crc32": f"{crc:08x}",
        "emitted_lines": line_count,
        "claim_limit": "This probe cannot show streaming workloads, other consoles, tokens per second, which tuple field caused a response, or an isolated row-buffer mechanism.",
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, required=True)
    parser.add_argument("--rom", type=Path, required=True)
    parser.add_argument("--case-list", type=Path, required=True)
    parser.add_argument("--build-receipt", type=Path, required=True)
    parser.add_argument("--preregistration", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = verify_capture(
            args.log.read_text(encoding="utf-8", errors="replace"),
            load_json(args.case_list), load_json(args.build_receipt),
            load_json(args.preregistration), args.rom.read_bytes(),
        )
    except (OSError, VerifyError, KeyError, ValueError, TypeError) as exc:
        print(f"FAIL: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    output = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        sys.stdout.write(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
